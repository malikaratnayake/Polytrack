import cv2
import numpy as np

from polytrack.scene_compensation import IlluminationNormaliser, StabiliseGlobalMotion


def _texture(seed=0, size=(270, 480)):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.normal(128, 40, size).clip(0, 255).astype(np.uint8), (0, 0), 2)


def _shift(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), img.shape[::-1], borderMode=cv2.BORDER_REPLICATE)


def test_recovers_a_known_shake_and_realigns_the_frame():
    base = _texture()
    stab = StabiliseGlobalMotion()
    stab.apply(base)                                  # becomes the reference
    shaken = _shift(base, 4.0, -3.0)
    fixed = stab.apply(shaken)
    assert abs(stab.last_shift[0] + 4.0) < 0.5 and abs(stab.last_shift[1] - 3.0) < 0.5
    inner = (slice(20, -20), slice(20, -20))
    assert np.abs(fixed[inner].astype(int) - base[inner].astype(int)).mean() < \
           np.abs(shaken[inner].astype(int) - base[inner].astype(int)).mean() / 3


def test_implausible_shift_or_weak_match_is_left_alone():
    base = _texture()
    stab = StabiliseGlobalMotion(max_shift_fraction=0.01)       # 4.8 px limit
    stab.apply(base)
    far = _shift(base, 30.0, 0.0)
    assert stab.apply(far) is far
    stab2 = StabiliseGlobalMotion()
    stab2.apply(base)
    unrelated = _texture(seed=5)
    assert stab2.apply(unrelated) is unrelated


def test_exposure_step_is_compensated_and_counted():
    norm = IlluminationNormaliser()
    img = _texture()
    for _ in range(5):
        norm.apply(img)
    darker = (img * 0.6).astype(np.uint8)
    out = norm.apply(darker)
    assert abs(float(np.median(out)) - float(np.median(img))) < 6
    assert norm.lighting_events == 1


def test_steady_light_is_untouched():
    norm = IlluminationNormaliser()
    img = _texture()
    assert norm.apply(img) is img and norm.lighting_events == 0


def test_correlation_response_does_not_decay_over_many_frames():
    """phaseCorrelate windows its inputs in place; the stored reference must
    not be dimmed a little more on every frame (regression)."""
    base = _texture()
    stab = StabiliseGlobalMotion()
    stab.apply(base)
    responses = [stab.estimate(_shift(base, 2.0, 1.0))[2] for _ in range(60)]
    assert min(responses) > 0.5 * max(responses)
    assert responses[-1] > 0.3
