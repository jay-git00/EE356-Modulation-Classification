"""
Dataset Builder for EE356 Modulation Classification
Uses 100% real Pluto SDR lab data collected via GNU Radio.
FILE-LEVEL SPLIT: 4 files for training, 1 file for testing per modulation.
Adds AWGN noise programmatically to simulate SNR range -10 to 20 dB.
"""
import os
import re
import numpy as np
import torch
from tqdm import tqdm
import config


def add_awgn(signal, snr_db):
    """Adds AWGN noise to reach a target SNR."""
    sig_power = np.mean(np.abs(signal)**2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (np.random.randn(len(signal)) + 1j * np.random.randn(len(signal)))
    return signal + noise


def load_all_raw_data():
    """Loads all raw IQ files and groups by modulation, keeping files separate."""
    # mod_data[mod_name] = list of (filename, [chunk1, chunk2, ...])
    mod_data = {mod: [] for mod in config.MODULATIONS}
    
    for filename in sorted(os.listdir(config.RAW_DATA_DIR)):
        filepath = os.path.join(config.RAW_DATA_DIR, filename)
        if os.path.isdir(filepath):
            continue
            
        prefix = re.match(r'^(8psk|16qam|64qam|[a-z]+)', filename)
        if prefix is None:
            continue
        prefix = prefix.group(1)
        
        if prefix not in config.FILE_PREFIX_MAP:
            print(f"  Skipping unknown file: {filename}")
            continue
            
        mod_name = config.FILE_PREFIX_MAP[prefix]
        data = np.fromfile(filepath, dtype=np.complex64)
        
        # Normalize to unit power
        power = np.mean(np.abs(data)**2)
        if power > 0:
            data = data / np.sqrt(power)
        
        # Chunk into SAMPLE_LENGTH segments
        chunks = []
        n_chunks = len(data) // config.SAMPLE_LENGTH
        for i in range(n_chunks):
            chunk = data[i * config.SAMPLE_LENGTH : (i + 1) * config.SAMPLE_LENGTH]
            chunks.append(chunk)
        
        mod_data[mod_name].append((filename, chunks))
    
    return mod_data


def build_samples(chunks_list, snr_range, augment_copies):
    """Generate augmented noisy samples from a list of chunks."""
    data, labels, snrs = [], [], []
    for snr in snr_range:
        for mod, chunks in chunks_list:
            label = config.MOD_TO_IDX[mod]
            for chunk in chunks:
                for _ in range(augment_copies):
                    noisy = add_awgn(chunk, snr)
                    iq = np.vstack((np.real(noisy), np.imag(noisy)))
                    data.append(iq)
                    labels.append(label)
                    snrs.append(snr)
    return data, labels, snrs


def generate_dataset():
    print("=" * 50)
    print("Building Dataset from Real Pluto SDR Lab Data")
    print("FILE-LEVEL SPLIT: Separate files for train vs test")
    print("=" * 50)
    
    mod_data = load_all_raw_data()
    
    # Print summary
    print("\nRaw data loaded:")
    for mod in config.MODULATIONS:
        n_files = len(mod_data[mod])
        total_chunks = sum(len(chunks) for _, chunks in mod_data[mod])
        print(f"  {mod:>8s}: {n_files} files, {total_chunks} chunks")
    
    # FILE-LEVEL SPLIT: last file -> test, rest -> train
    train_chunks = []  # list of (mod_name, [chunks])
    test_chunks = []
    
    for mod in config.MODULATIONS:
        files = mod_data[mod]
        if len(files) == 0:
            print(f"  WARNING: No data for {mod}!")
            continue
        
        # Use all but last file for training, last file for testing
        n_train = max(1, len(files) - 1)
        train_files = files[:n_train]
        test_files = files[n_train:]
        
        for fname, chunks in train_files:
            train_chunks.append((mod, chunks))
        for fname, chunks in test_files:
            test_chunks.append((mod, chunks))
        
        print(f"  {mod:>8s}: {len(train_files)} train files, {len(test_files)} test files")
    
    # Build training set (more augmentation copies)
    print("\nGenerating training samples...")
    train_data, train_labels, train_snrs = build_samples(
        train_chunks, config.SNR_RANGE, config.AUGMENT_COPIES
    )
    
    # Build test set (fewer augmentation copies since we just need enough to evaluate)
    print("Generating test samples...")
    test_data, test_labels, test_snrs = build_samples(
        test_chunks, config.SNR_RANGE, config.TEST_AUGMENT_COPIES
    )
    
    train_data = torch.tensor(np.array(train_data), dtype=torch.float32)
    train_labels = torch.tensor(train_labels, dtype=torch.long)
    train_snrs = torch.tensor(train_snrs, dtype=torch.long)
    
    test_data = torch.tensor(np.array(test_data), dtype=torch.float32)
    test_labels = torch.tensor(test_labels, dtype=torch.long)
    test_snrs = torch.tensor(test_snrs, dtype=torch.long)
    
    print(f"\nTrain set: {train_data.shape[0]} samples")
    print(f"Test set:  {test_data.shape[0]} samples")
    
    torch.save({
        'train_data': train_data,
        'train_labels': train_labels,
        'train_snrs': train_snrs,
        'test_data': test_data,
        'test_labels': test_labels,
        'test_snrs': test_snrs,
    }, config.DATASET_PATH)
    
    print(f"Saved to {config.DATASET_PATH}")


if __name__ == "__main__":
    np.random.seed(42)
    generate_dataset()
