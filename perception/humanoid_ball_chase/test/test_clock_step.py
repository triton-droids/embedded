import pytest

from humanoid_ball_chase.clock_step import ClockStep


class Clocks:
    def __init__(self):
        self.mono, self.offset, self.read_s = 100.0, 1.7e9, 0.0

    def monotonic(self):
        self.mono += self.read_s
        return self.mono

    def wall(self):
        return self.mono + self.offset


@pytest.fixture
def clocks():
    return Clocks()


@pytest.fixture
def step(clocks):
    s = ClockStep(clocks.wall, clocks.monotonic)
    s.poll()
    return s


def advance(clocks, step, seconds=0.0):
    clocks.mono += 0.05
    clocks.offset += seconds
    return step.poll()


@pytest.mark.parametrize('seconds', [1478.02, -1478.02, 3.0])
def test_old_camera_time_is_corrected_until_the_camera_follows(clocks, step, seconds):
    assert step.correction(0.15, 1.0, 0.01) == 0.0
    assert advance(clocks, step, seconds) == pytest.approx(seconds, abs=1e-3)
    assert advance(clocks, step) == 0.0                                     # reported once
    for _ in range(3):
        assert step.correction(seconds + 0.15, 1.0, 0.01) == pytest.approx(seconds, abs=1e-3)
    assert step.correction(0.15, 1.0, 0.01) == 0.0                          # it has followed
    assert step.correction(seconds + 0.15, 1.0, 0.01) == 0.0                # and stays so


def test_images_old_for_another_reason_stay_old(clocks, step):
    assert step.correction(1478.0, 1.0, 0.01) == 0.0                        # no step was seen
    advance(clocks, step, 1478.0)
    assert step.correction(1480.0, 1.0, 0.01) == 0.0                        # 2 s old in truth
    assert step.correction(700.0, 1.0, 0.01) == 0.0
    assert step.correction(1477.5, 1.0, 0.01) == 0.0                        # from the future


def test_two_steps_add_up(clocks, step):
    advance(clocks, step, 1478.0)
    advance(clocks, step, -8.0)
    assert step.correction(1470.2, 1.0, 0.01) == pytest.approx(1470.0, abs=1e-3)


def test_gradual_correction_and_an_interrupted_read_are_no_step(clocks, step):
    for _ in range(100):
        assert advance(clocks, step, 0.004) == 0.0                          # 0.4 s in 5 s
    clocks.read_s = 0.5                                                     # preempted mid-read
    assert step.poll() == 0.0
    clocks.read_s = 0.0
    assert advance(clocks, step) == 0.0
    assert step.correction(0.5, 0.35, 0.01) == 0.0
