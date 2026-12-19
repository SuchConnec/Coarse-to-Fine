"""Clock and model extent limits of the isolated long W01 C64R1 Engine."""

INTEGRATION_STEP_S = 0.5e-6
MAX_END_S = .202
MAX_NATIVE_STEPS = 404001
MAX_NOMINAL_BINS = (MAX_NATIVE_STEPS + 3) // 4
MAX_AFFINE_ROWS = (MAX_NATIVE_STEPS + 1) // 2
