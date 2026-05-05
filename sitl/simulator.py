import os
from .sim_base import Simulator
import numpy as np
import time
from scipy.spatial.transform import Rotation as R
try:
    import rerun as rr
except ImportError:  # rerun is optional for headless experiment mode
    rr = None
import torch

from .drone_env import QuadcopterEnv
from .quaternion_utils import rotate_vector_by_quaternion_conj
from .experiment import ExperimentRecorder, RcCallable

motor_action_remapping = [3,0,1,2] # this is necessary because in betaflight's sitl.c the motor commands are reordered before being sent out

class L2F(Simulator):

    def __init__(self,
            PORT_PWM = 9002,    # Receive RPMs (from Betaflight)
            PORT_STATE = 9003,  # Send state (to Betaflight)
            PORT_RC = 9004,     # Send RC input (to Betaflight)
            UDP_IP = "127.0.0.1",
            SIMULATOR_MAX_RC_CHANNELS=16, # https://github.com/betaflight/betaflight/blob/a94083e77d6258bbf9b8b5388a82af9498c923e9/src/platform/SIMULATOR/target/SITL/target.h#L238
            AUTO_ARM=False,
            parameters_file=None,
            experiment_mode: bool = False,
            pin_mode: str = "off",          # "off" | "kinematics" | "full"
            rc_source: RcCallable | None = None,
            recorder: ExperimentRecorder | None = None,
        ):
        super().__init__(PORT_PWM, PORT_STATE, PORT_RC, UDP_IP, SIMULATOR_MAX_RC_CHANNELS)

        # Find parameters file
        if parameters_file:
            config_path = parameters_file
        else:
            raise FileNotFoundError(
                f"No parameters file provided"
                "Please provide parameters_file argument."
            )

        # Initialize physics engine from drone_env
        self.env = QuadcopterEnv(
            num_envs=1,
            config_path=config_path,
            dt=1/500,
            render_mode="human",  # drone_env handles rendering
            device="cpu",
            dynamics_randomization_delta=0.0,
            observation_delay_steps=0,
            autoreset=False  # Simulator handles its own reset logic
        )
        self.env.reset()

        # Store max_rpm for compatibility
        self.max_rpm = self.env._max_rpm

        self.previous_time = None

        self.experiment_mode = experiment_mode
        self.pin_mode = pin_mode
        self.rc_source = rc_source
        self.recorder = recorder
        self._sim_t0 = None
        self._step_count = 0

        # Initialize rerun with web viewer
        # rr.init("Quadcopter_Simulator", spawn=False)
        # server_uri = rr.serve_grpc()

        # Connect the web viewer to the gRPC server and open it in the browser
        # rr.serve_web_viewer(connect_to=server_uri)

        # print(f"Web viewer available at {server_uri}")
        self.joystick_values = [0]*8
        if AUTO_ARM:
            self.joystick_values[4] = 2000
            self.joystick_values[5] = 2000

        # Velocity estimation via EMA-filtered finite differences (matches real_deployment)
        self.velocity_filter_alpha = 1.0#0.3
        self._prev_position = None
        self._prev_time = None
        self._filtered_velocity = np.zeros(3)

    def set_joystick_channels(self, joystick_values):
        self.joystick_values = joystick_values

    async def step(self, motor_input):
        # simulation_dt = time.time() - self.previous_time
        # self.previous_time = time.time()

        # # Update env dt
        # self.env.dt = simulation_dt
        simulation_dt = self.env.dt

        # Store previous velocity for accelerometer calculation
        prev_velocity = self.env._velocity[0].clone()

        # Convert motor input from Betaflight [0,1] to actions [-1,1]
        action = np.array(motor_input)[motor_action_remapping] * 2 - 1
        actions_tensor = torch.tensor(action, dtype=torch.float32, device=self.env.device).unsqueeze(0)

        # Step physics (bypass decimation, step once with current dt)
        self.env._actions = actions_tensor.clone().clamp(-1.0, 1.0)
        actions_0_1 = self.env._max_rpm * (self.env._actions + 1.0) / 2.0
        self.env._step_once(actions_0_1)

        # Compute accelerometer (specific force in body frame)
        velocity_change = self.env._velocity[0] - prev_velocity
        acceleration_world = velocity_change / simulation_dt
        gravity_world = torch.tensor([0.0, 0.0, -9.81], device=self.env.device)
        specific_force_world = acceleration_world - gravity_world
        # Transform to body frame
        specific_force_body = rotate_vector_by_quaternion_conj(
            specific_force_world.unsqueeze(0),
            self.env._quaternion
        )[0]
        accelerometer = specific_force_body.cpu().numpy()

        # Extract state
        position = self.env._position[0].cpu().numpy()
        quaternion = self.env._quaternion[0].cpu().numpy()  # (w, x, y, z)
        angular_velocity = self.env._angular_velocity[0].cpu().numpy()
        rotor_speeds = self.env._rotor_speeds[0].cpu().numpy()

        # Estimate velocity via EMA-filtered finite differences (matches real_deployment)
        current_time = time.time()
        if self._prev_position is None or self._prev_time is None:
            self._prev_position = position.copy()
            self._prev_time = current_time
            linear_velocity_obs = np.zeros(3)
        else:
            dt = self.env.dt#current_time - self._prev_time
            raw_velocity = (position - self._prev_position) / dt
            alpha = self.velocity_filter_alpha
            self._filtered_velocity = alpha * raw_velocity + (1 - alpha) * self._filtered_velocity
            linear_velocity_obs = self._filtered_velocity
            self._prev_position = position.copy()
            self._prev_time = current_time

        linear_velocity_obs = self.env._velocity[0].cpu().numpy()

        # State pinning (overrides physics integration; rotor speeds untouched)
        if self.pin_mode in ("kinematics", "full"):
            self.env._position[0] = torch.tensor([0.0, 0.0, 1.0], device=self.env.device)
            self.env._velocity[0] = 0.0
            position = self.env._position[0].cpu().numpy()
            linear_velocity_obs = np.zeros(3)
            self._filtered_velocity = np.zeros(3)
        if self.pin_mode == "full":
            self.env._quaternion[0] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.env.device)
            self.env._angular_velocity[0] = 0.0
            quaternion = np.array([1.0, 0.0, 0.0, 0.0])
            angular_velocity = np.zeros(3)

        # Ground collision handling (only when not pinning)
        if self.pin_mode == "off" and position[2] <= 0.0:
            position[2] = 0.0
            self.env._position[0, 2] = 0.0
            self.env._velocity[0] = 0.0
            self.env._quaternion[0] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.env.device)
            self.env._angular_velocity[0] = 0.0
            linear_velocity_obs = np.zeros(3)
            self._filtered_velocity = np.zeros(3)
            angular_velocity = np.zeros(3)
            quaternion = np.array([1.0, 0.0, 0.0, 0.0])

        # Build RC channels to send to Betaflight.
        # Experiment mode: take 16 channels straight from rc_source(t); skip state encoding.
        # Normal mode: joystick on 0-7, state-feedback for NN policy on 7-15.
        if self.experiment_mode:
            sim_t = self._step_count * self.env.dt
            self._step_count += 1
            if self.rc_source is not None:
                rc_vals = list(self.rc_source(sim_t))
                if len(rc_vals) < self.SIMULATOR_MAX_RC_CHANNELS:
                    rc_vals += [1500] * (self.SIMULATOR_MAX_RC_CHANNELS - len(rc_vals))
                channels = rc_vals[: self.SIMULATOR_MAX_RC_CHANNELS]
            else:
                channels = [1500] * self.SIMULATOR_MAX_RC_CHANNELS
            self.set_rc_channels(channels)
            if self.recorder is not None:
                self.recorder.record(
                    t=sim_t,
                    motor_cmd=motor_input,
                    rotor_rpm=rotor_speeds,
                    ang_vel=angular_velocity,
                    quat=quaternion,
                    position=position,
                    rc=channels,
                )
            return position, quaternion, linear_velocity_obs, angular_velocity, accelerometer, 101325, rotor_speeds

        quat_xyzw = np.array([quaternion[1], quaternion[2], quaternion[3], quaternion[0]])
        orientation_rot = R.from_quat(quat_xyzw, scalar_first=False)

        # Use quaternion xyz components for transmission (qw can be recovered from unit constraint)
        # Ensure canonical form where qw >= 0
        quat_for_tx = quaternion.copy()  # (w, x, y, z) format
        if quat_for_tx[0] < 0:
            quat_for_tx = -quat_for_tx
        quat_xyz = quat_for_tx[1:4]  # (x, y, z) - always in [-1, 1] for unit quaternions

        # Compute body frame setpoint error: R^T * (target - position)
        # Target is [0, 0, 1] (hover at 1m height)
        target_position = np.array([0.0, 0.0, 1.0])
        self.env._desired_pos_w = torch.tensor(target_position, dtype=torch.float32).unsqueeze(0)
        self.env._desired_quat_w = torch.tensor([1,0,0,0],dtype=torch.float32).unsqueeze(0)
        position_error_world = target_position - position
        # Rotate to body frame using R^T (inverse rotation)
        body_setpoint_error = orientation_rot.inv().apply(position_error_world)

        # Compute body frame velocity: R^T * world_velocity
        body_velocity = orientation_rot.inv().apply(linear_velocity_obs)

        rescale = lambda v: max(988, min(2012, int((v + 1) * 512 + 988)))  # PWM: [-1, 1] -> [988, 2012], matches real hardware
        channels = [*self.joystick_values, *([0]*8)]
        # Channels 7-9: body frame setpoint error (direct NN input)
        channels[7] = rescale(body_setpoint_error[0])
        channels[8] = rescale(body_setpoint_error[1])
        channels[9] = rescale(body_setpoint_error[2])
        # Channels 10-12: body frame velocity (direct NN input)
        channels[10] = rescale(body_velocity[0])
        channels[11] = rescale(body_velocity[1])
        channels[12] = rescale(body_velocity[2])
        # Channels 13-15: quaternion xyz components (qw recovered via unit constraint)
        # quat_xyz is always in [-1, 1] for unit quaternions, no clamping needed
        channels[13] = rescale(quat_xyz[0])
        channels[14] = rescale(quat_xyz[1])
        channels[15] = rescale(quat_xyz[2])

        if rr is not None:
            rr.log("rc/joystick/roll", rr.Scalars(float(self.joystick_values[0])))
            rr.log("rc/joystick/pitch", rr.Scalars(float(self.joystick_values[1])))
            rr.log("rc/joystick/throttle", rr.Scalars(float(self.joystick_values[2])))
            rr.log("rc/joystick/yaw", rr.Scalars(float(self.joystick_values[3])))
            rr.log("rc/joystick/arm", rr.Scalars(float(self.joystick_values[4])))
            rr.log("rc/joystick/mode", rr.Scalars(float(self.joystick_values[5])))
            rr.log("rc/joystick/aux3", rr.Scalars(float(self.joystick_values[6])))
            rr.log("rc/joystick/aux4", rr.Scalars(float(self.joystick_values[7])))
            rr.log("rc/state/body_setpoint_error_x", rr.Scalars(float(body_setpoint_error[0])))
            rr.log("rc/state/body_setpoint_error_y", rr.Scalars(float(body_setpoint_error[1])))
            rr.log("rc/state/body_setpoint_error_z", rr.Scalars(float(body_setpoint_error[2])))
            rr.log("rc/state/body_velocity_x", rr.Scalars(float(body_velocity[0])))
            rr.log("rc/state/body_velocity_y", rr.Scalars(float(body_velocity[1])))
            rr.log("rc/state/body_velocity_z", rr.Scalars(float(body_velocity[2])))
            rr.log("rc/state/quat_x", rr.Scalars(float(quat_xyz[0])))
            rr.log("rc/state/quat_y", rr.Scalars(float(quat_xyz[1])))
            rr.log("rc/state/quat_z", rr.Scalars(float(quat_xyz[2])))

        self.set_rc_channels(channels)

        return position, quaternion, linear_velocity_obs, angular_velocity, accelerometer, 101325, rotor_speeds

    def reset(self):
        """Reset env state and step counters; rotor speeds clear too."""
        self.env.reset()
        self._step_count = 0
        self._sim_t0 = None
        self._prev_position = None
        self._prev_time = None
        self._filtered_velocity = np.zeros(3)

    async def run(self):
        self.previous_time = time.time()
        await super().run()
