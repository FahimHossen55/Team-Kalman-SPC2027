"""Signal, window and training settings of the G3 run. Changing a signal setting breaks compatibility with the weights."""

# ---------------- video and face pipeline ----------------
FPS_TARGET = 30            # every video is re-timed to this frame rate by FFmpeg
LONG_SIDE = 800            # FFmpeg re-scales frames so the long side is this many pixels
N_GRID = 5                 # 5 x 5 = 25 ROI blocks
SKIN_MIN_PIX = 20          # a block is valid in a frame only with at least this many skin pixels
DET_WIDTH, SMOOTH_N = 320, 5
ROI_W, ROI_TOP, ROI_BOT = 2.0, 0.8, 1.8      # ROI geometry in units of eye distance
DEBUG_FRAME = 150
FACE_SZ = 48               # size of the saved face crop + skin mask
FACE_PARAMS = {"DET_WIDTH": DET_WIDTH, "SMOOTH_N": SMOOTH_N, "ROI_W": ROI_W, "ROI_TOP": ROI_TOP, "ROI_BOT": ROI_BOT,
               "N_GRID": N_GRID, "DEBUG_FRAME": DEBUG_FRAME, "LONG_SIDE": LONG_SIDE, "FPS_TARGET": FPS_TARGET}
YUNET_NAME = "face_detection_yunet_2023mar.onnx"

# ---------------- clips and HR bins ----------------
WIN = 300                  # frames per clip (10 s)
STEP_SEC = 0.5             # sliding-window step
STEP = int(round(STEP_SEC * FPS_TARGET))
SEQ_LEN = 6                # adjacent clips fed to the GRU
COLOR_SPACE = "YUV"
HR_BAND_BPM = (42, 180)
BIN_LO, BIN_HI, BIN_W = 40, 180, 2
NB = (BIN_HI - BIN_LO) // BIN_W + 1
LABEL_SIGMA = 3.0          # Gaussian label smoothing over the HR bins (bpm)
WAVE_NFFT = 2048

# ---------------- data filtering ----------------
MIN_DET_RATE = 0.30
MIN_LABEL_OK = 0.70        # a clip is used only if at least 70 % of its HR labels are valid
MMHE_FILTER_ERR = 20.0

# ---------------- training ----------------
SEEDS = (42, 43, 44)
EPOCHS, ITERS_PER_EPOCH, BATCH_SEQ = 30, 50, 16
LR, GRAD_CLIP = 1e-3, 5.0
LAMBDA_SMOOTH, SMOOTH_WARMUP = 10.0, 0.3
SPEED_AUG = (0.85, 1.2)
BALANCE_ALPHA = 0.5        # 0 = sample by length, 1 = every (dataset x skin-tone) cell equally likely
W_GT, W_BIN, W_WAVE, W_CONC = 1.0, 2.0, 1.0, 1.0
KE, READ, SIG0 = 3.0, 2.0, 2.0     # sensor model: electrons per DN, read noise (DN), baseline pixel noise (DN)

# ---------------- the submitted system ----------------
ENSEMBLE = ("F25_s42", "F25_s43", "F25_s44", "F50_s42", "F50_s43", "F50_s44")
SINGLE = ("F50_s42",)
