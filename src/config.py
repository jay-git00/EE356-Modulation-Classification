import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'comms_project', 'comms proj')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
DATASET_PATH = os.path.join(BASE_DIR, 'dataset.pt')

# Modulation Schemes (12 total: 4 Analog + 8 Digital)
# Matches exactly what was collected in the lab via Pluto SDR
MODULATIONS = [
    'DSB-SC', 'DSB-TC', 'SSB-SC', 'FM',             # Analog (4)
    'ASK', 'FSK', 'BPSK', 'QPSK', '8-PSK',          # Digital (8)
    '16-QAM', '64-QAM', 'MSK'
]
MOD_TO_IDX = {mod: i for i, mod in enumerate(MODULATIONS)}
IDX_TO_MOD = {i: mod for i, mod in enumerate(MODULATIONS)}

# Mapping from file prefix to modulation name
FILE_PREFIX_MAP = {
    'dsbsc': 'DSB-SC',
    'dsbtc': 'DSB-TC',
    'ssbsc': 'SSB-SC',
    'fm': 'FM',
    'ask': 'ASK',
    'fsk': 'FSK',
    'bpsk': 'BPSK',
    'qpsk': 'QPSK',
    '8psk': '8-PSK',
    '16qam': '16-QAM',
    '64qam': '64-QAM',
    'msk': 'MSK',
}

SNR_RANGE = list(range(-10, 22, 2))  # -10 to 20 dB, step 2
SAMPLE_LENGTH = 1024  # Each 4096-sample file -> 4 chunks of 1024
AUGMENT_COPIES = 20   # Number of noisy copies per chunk per SNR level (train)
TEST_AUGMENT_COPIES = 10  # Number of noisy copies per chunk per SNR level (test)

# Simulation Parameters
SAMPLE_RATE = 800e3  # From your GNU Radio flowgraph

# Training Parameters
BATCH_SIZE = 256
EPOCHS = 20
LEARNING_RATE = 0.001
