import math

class Agent:
    def __init__(self):
        self.VEL_KICK = 0.09
        self.CENTER_EQ = 2.0
        self.NEAR_WALL = 0.15
        self.CENTER_ACCEL_LOW = 3.5
        self.CENTER_ACCEL_HIGH = 5.0
        self.SIDEBAL_BRAKE = 0.35
        self.SIDEBAL_ACCEL = 0.10
        self.VEL_ACCEL_LIMIT = 2.5

    def _safe(self, x, BIG=1e6):
        try:
            if x is None or math.isinf(x) or math.isnan(x):
                return BIG
            return float(x)
        except:
            return BIG

    def chooseAction(self, obs, possibleActions):
        L, ML, C, MR, R = [self._safe(v) for v in obs.get('lidar', [1e6]*5)]
        v = float(obs.get('velocity', 0.0))

        def act(steer, throttle):
            a = (steer, throttle)
            return a if a in possibleActions else ('straight', 'coast')

        side_balance = L - R

        if v < self.VEL_KICK:
            return act('straight', 'accelerate')
        if C == self.CENTER_EQ:
            return act('straight', 'coast')
        if L < self.NEAR_WALL:
            return act('right', 'coast')
        if R < self.NEAR_WALL:
            return act('left', 'coast')
        if (self.CENTER_ACCEL_LOW < C < self.CENTER_ACCEL_HIGH):
            return act('straight', 'accelerate')
        if side_balance > self.SIDEBAL_BRAKE:
            return act('left', 'brake')
        if side_balance > self.SIDEBAL_ACCEL:
            return act('left', 'accelerate')
        if side_balance < -self.SIDEBAL_BRAKE:
            return act('right', 'brake')
        if side_balance < -self.SIDEBAL_ACCEL:
            return act('right', 'accelerate')
        if v < self.VEL_ACCEL_LIMIT:
            return act('straight', 'accelerate')
        return act('straight', 'coast')
