# test_complete.py - COMPLETE TEST WITH ALL FEATURES
import sys
import os
import time
import threading
import numpy as np
import analyzers_cpp_optimized as analyzers

# ============================================================
# CONFIGURATION SECTION - ALL PARAMETERS WORK NOW!
# ============================================================

# Network Architecture
HIDDEN_SIZE = 256          # Options: 64, 128, 256, 512
NUM_LAYERS = 10            # Options: 2, 3, 4, 5, 6, 8, 10

# Training Parameters
EPOCHS = 50                # Options: 10, 20, 30, 50, 100
BATCH_SIZE = 1024          # Options: 16, 32, 64, 128, 256, 512, 1024
LEARNING_RATE = 0.01      # Options: 0.0001, 0.0005, 0.001, 0.005, 0.01
CLIP_THRESHOLD = 10.0       # Options: 1, 2, 5, 10
NUM_THREADS = 32            # Options: 1, 2, 4, 8, 16, 32

# Data Parameters
SAMPLE_LIMIT = None        # Options: None (all), 1000, 5000, 10000, 50000
LOOKBACK = 20              # Options: 10, 15, 20, 25, 30
LOOKAHEAD = 8              # Options: 5, 8, 10, 15
THRESHOLD = 2              # Options: 1, 2, 3, 4, 5 (price movement threshold)

# GIL Testing
TEST_GIL_RELEASE = True    # Set to True to test GIL release
GIL_MONITOR_INTERVAL = 0.1 # Seconds between GIL checks

# File Path
BIN_PATH = "data_storage/historical_bin/eurusd_30s_2025_2026.bin"

# OpenMP Threads (for C++ parallelization)
os.environ['OMP_NUM_THREADS'] = str(NUM_THREADS)

# ============================================================
# DATA LOADING & PREPARATION (VECTORIZED)
# ============================================================

def load_bin_data_fast(bin_path):
    """Load .bin file using numpy for speed"""
    try:
        with open(bin_path, 'rb') as f:
            num = np.frombuffer(f.read(4), dtype=np.uint32)[0]
            price_levels = np.frombuffer(f.read(num), dtype=np.uint8)
            directions = np.frombuffer(f.read(num), dtype=np.int8)
        return price_levels, directions
    except Exception as e:
        print(f"   Error loading: {e}")
        return None, None

def prepare_training_data_vectorized(price_levels, directions, lookback=20, lookahead=8, threshold=2):
    """
    VECTORIZED data preparation - super fast using numpy operations
    """
    price_levels = price_levels.astype(np.int16)
    n = len(price_levels)
    num_samples = n - lookback - lookahead
    
    if num_samples <= 0:
        return np.array([]), np.array([])
    
    # Pre-allocate
    inputs = np.zeros((num_samples, lookback * 2), dtype=np.float32)
    targets = np.zeros((num_samples, 3), dtype=np.float32)
    
    # Vectorized sliding window using numpy slicing
    for j in range(lookback):
        # Price levels
        inputs[:, j] = price_levels[j:n - lookback - lookahead + j] / 120.0
        # Directions
        inputs[:, lookback + j] = (directions[j:n - lookback - lookahead + j] + 1) / 2.0
    
    # Calculate targets
    current = price_levels[lookback:n - lookahead]
    future = price_levels[lookback + lookahead:n]
    
    # Vectorized conditions
    buy_mask = future > current + threshold
    sell_mask = future < current - threshold
    hold_mask = ~(buy_mask | sell_mask)
    
    targets[buy_mask, 0] = 1.0
    targets[sell_mask, 1] = 1.0
    targets[hold_mask, 2] = 1.0
    
    return inputs, targets

# ============================================================
# GIL MONITOR (Tests if Python can run during C++ training)
# ============================================================

class GILMonitor:
    """Monitor to check if GIL is being released during C++ execution"""
    
    def __init__(self, interval=0.1):
        self.interval = interval
        self.counter = 0
        self.running = False
        self.thread = None
        self.start_time = 0
        
    def _monitor(self):
        """Background thread that runs if GIL is released"""
        while self.running:
            self.counter += 1
            if self.counter % 10 == 0:  # Print every 10th tick
                elapsed = time.time() - self.start_time
                print(f"   [GIL Monitor] Tick {self.counter} at {elapsed:.1f}s")
            time.sleep(self.interval)
    
    def start(self):
        """Start the monitor thread"""
        self.running = True
        self.counter = 0
        self.start_time = time.time()
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()
        print(f"   GIL Monitor started (interval: {self.interval}s)")
        return self.counter
    
    def stop(self):
        """Stop the monitor thread and return stats"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)
        duration = time.time() - self.start_time
        return {
            "counter": self.counter,
            "duration": duration,
            "interval": self.interval,
            "expected_ticks": int(duration / self.interval),
            "efficiency": (self.counter / (duration / self.interval)) * 100 if duration > 0 else 0
        }

# ============================================================
# PROGRESS MONITOR (Shows training progress in real-time)
# ============================================================

class ProgressMonitor:
    """Monitor training progress from a separate thread"""
    
    def __init__(self):
        self.epoch = 0
        self.loss = 0
        self.running = False
        self.thread = None
        
    def _monitor(self):
        while self.running:
            time.sleep(1)
            if self.epoch > 0:
                print(f"   [Progress] Epoch {self.epoch}, Loss: {self.loss:.4f}")
    
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()
        
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)
            
    def update(self, epoch, loss):
        self.epoch = epoch
        self.loss = loss

# ============================================================
# MAIN TEST FUNCTION
# ============================================================

def run_full_test():
    """Run complete test with all features"""
    
    print("=" * 80)
    print("🧪 COMPLETE NEURAL NETWORK TRAINING TEST")
    print("=" * 80)
    
    # Display configuration
    print("\n" + "=" * 40)
    print("📋 CONFIGURATION")
    print("=" * 40)
    print(f"   Network: 40 → {HIDDEN_SIZE} × {NUM_LAYERS} → 3")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Batch Size: {BATCH_SIZE} (configurable)")
    print(f"   Learning Rate: {LEARNING_RATE}")
    print(f"   Clip Threshold: {CLIP_THRESHOLD}")
    print(f"   Threads: {NUM_THREADS}")
    print(f"   Sample Limit: {SAMPLE_LIMIT if SAMPLE_LIMIT else 'All'}")
    print(f"   Lookback: {LOOKBACK}, Lookahead: {LOOKAHEAD}, Threshold: {THRESHOLD}")
    print(f"   GIL Testing: {'Enabled' if TEST_GIL_RELEASE else 'Disabled'}")
    
    # ============================================================
    # STEP 1: Load Data
    # ============================================================
    print("\n" + "=" * 40)
    print("📂 STEP 1: Loading Data")
    print("=" * 40)
    
    start_load = time.time()
    
    if not os.path.exists(BIN_PATH):
        print(f"   ❌ File not found: {BIN_PATH}")
        print(f"   💡 Using synthetic data instead...")
        num_synthetic = 100000
        price_levels = np.random.randint(50, 100, num_synthetic).astype(np.uint8)
        directions = np.random.choice([-1, 0, 1], num_synthetic).astype(np.int8)
        print(f"   ✅ Created {num_synthetic} synthetic candles")
        data_source = "synthetic"
    else:
        price_levels, directions = load_bin_data_fast(BIN_PATH)
        if price_levels is None:
            print(f"   ❌ Failed to load data, exiting")
            return
        print(f"   ✅ Loaded {len(price_levels)} candles from file")
        data_source = "real"
    
    load_time = time.time() - start_load
    print(f"   Load time: {load_time:.3f}s")
    
    # ============================================================
    # STEP 2: Prepare Training Data (Vectorized)
    # ============================================================
    print("\n" + "=" * 40)
    print("🔄 STEP 2: Preparing Training Data")
    print("=" * 40)
    
    start_prep = time.time()
    
    inputs, targets = prepare_training_data_vectorized(
        price_levels, directions, 
        lookback=LOOKBACK, 
        lookahead=LOOKAHEAD, 
        threshold=THRESHOLD
    )
    
    prep_time = time.time() - start_prep
    print(f"   Total samples generated: {len(inputs):,}")
    print(f"   Preparation time: {prep_time:.3f}s")
    print(f"   Speed: {len(inputs)/prep_time:.0f} samples/second")
    
    # Limit samples if specified
    if SAMPLE_LIMIT and SAMPLE_LIMIT < len(inputs):
        inputs = inputs[:SAMPLE_LIMIT]
        targets = targets[:SAMPLE_LIMIT]
        print(f"   Limited to: {SAMPLE_LIMIT:,} samples")
    
    # Data statistics
    print(f"\n   Input shape: {inputs.shape}")
    print(f"   Target shape: {targets.shape}")
    print(f"   Input dtype: {inputs.dtype}")
    print(f"   Memory usage: {inputs.nbytes / 1024 / 1024:.2f} MB")
    
    # Class distribution
    buy_count = np.sum(targets[:, 0])
    sell_count = np.sum(targets[:, 1])
    hold_count = np.sum(targets[:, 2])
    
    print(f"\n   📊 Class Distribution:")
    print(f"      BUY:  {buy_count:,} ({buy_count/len(targets)*100:.1f}%)")
    print(f"      SELL: {sell_count:,} ({sell_count/len(targets)*100:.1f}%)")
    print(f"      HOLD: {hold_count:,} ({hold_count/len(targets)*100:.1f}%)")
    
    # ============================================================
    # STEP 3: Create Neural Network
    # ============================================================
    print("\n" + "=" * 40)
    print("🧠 STEP 3: Creating Neural Network")
    print("=" * 40)
    
    nn = analyzers.ParallelNeuralNetwork(40, HIDDEN_SIZE, 3, NUM_LAYERS)
    
    # Apply configuration BEFORE training
    print(f"\n   ⚙️ Applying configuration:")
    nn.set_batch_size(BATCH_SIZE)
    nn.set_learning_rate(LEARNING_RATE)
    nn.set_clip_threshold(CLIP_THRESHOLD)
    nn.set_num_threads(NUM_THREADS)
    
    # Verify settings
    print(f"\n   ✅ Current settings:")
    print(f"      Batch size: {nn.get_batch_size()}")
    print(f"      Learning rate: {nn.get_learning_rate()}")
    print(f"      Threads: {nn.get_num_threads()}")
    
    # ============================================================
    # STEP 4: Training
    # ============================================================
    print("\n" + "=" * 40)
    print("🚀 STEP 4: Training")
    print("=" * 40)
    print(f"   Training on {len(inputs):,} samples for {EPOCHS} epochs")
    print(f"   Batch size: {BATCH_SIZE} ({len(inputs)//BATCH_SIZE if BATCH_SIZE else 0} batches per epoch)")
    print("-" * 60)
    
    # Start GIL monitor if enabled
    gil_monitor = None
    if TEST_GIL_RELEASE:
        print("\n🔬 Starting GIL Monitor (tests if Python runs during C++ training)")
        gil_monitor = GILMonitor(interval=GIL_MONITOR_INTERVAL)
        gil_monitor.start()
    
    # Training
    start_train = time.time()
    
    try:
        nn.train_parallel(inputs, targets, epochs=EPOCHS)
    except KeyboardInterrupt:
        print("\n   ⚠️ Training interrupted by user")
    except Exception as e:
        print(f"\n   ❌ Training error: {e}")
        raise
    
    train_time = time.time() - start_train
    
    # Stop GIL monitor
    gil_stats = None
    if gil_monitor:
        gil_stats = gil_monitor.stop()
    
    print("-" * 60)
    print(f"\n   ✅ Training completed!")
    print(f"   Training time: {train_time:.2f} seconds")
    print(f"   Speed: {len(inputs) * EPOCHS / train_time:.0f} samples/second")
    print(f"   Time per epoch: {train_time / EPOCHS:.2f}s")
    
    # ============================================================
    # STEP 5: GIL Analysis
    # ============================================================
    if gil_stats:
        print("\n" + "=" * 40)
        print("🔬 STEP 5: GIL Release Analysis")
        print("=" * 40)
        print(f"   Monitor ran for: {gil_stats['duration']:.2f}s")
        print(f"   Background thread ticks: {gil_stats['counter']}")
        print(f"   Expected ticks (if GIL free): {gil_stats['expected_ticks']}")
        print(f"   Efficiency: {gil_stats['efficiency']:.1f}%")
        
        if gil_stats['efficiency'] > 70:
            print(f"\n   ✅ SUCCESS: GIL WAS PROPERLY RELEASED!")
            print(f"   Background thread ran {gil_stats['counter']} times during training")
        elif gil_stats['efficiency'] > 30:
            print(f"\n   ⚠️ PARTIAL GIL RELEASE")
            print(f"   Some background execution occurred")
        else:
            print(f"\n   ❌ GIL WAS NOT RELEASED")
            print(f"   Background thread was blocked during training")
    
    # ============================================================
    # STEP 6: Prediction Test
    # ============================================================
    print("\n" + "=" * 40)
    print("📊 STEP 6: Prediction Test")
    print("=" * 40)
    
    # Test single prediction
    test_input = np.random.randn(40).astype(np.float32)
    start_pred = time.time()
    output = nn.predict(test_input)
    pred_time = time.time() - start_pred
    
    print(f"   Test input shape: (40,)")
    print(f"   Output: [{output[0]:.4f}, {output[1]:.4f}, {output[2]:.4f}]")
    print(f"   Predicted class: {np.argmax(output)} (0=BUY, 1=SELL, 2=HOLD)")
    print(f"   Prediction confidence: {np.max(output):.2%}")
    print(f"   Prediction time: {pred_time*1000:.3f} ms")
    
    # Test batch prediction
    batch_size_pred = 100
    test_batch = np.random.randn(batch_size_pred, 40).astype(np.float32)
    start_batch = time.time()
    batch_outputs = [nn.predict(test_batch[i]) for i in range(batch_size_pred)]
    batch_time = time.time() - start_batch
    
    print(f"\n   Batch prediction ({batch_size_pred} samples):")
    print(f"      Total time: {batch_time:.3f}s")
    print(f"      Average: {batch_time/batch_size_pred*1000:.2f} ms/sample")
    
    # ============================================================
    # STEP 7: Save/Load Test
    # ============================================================
    print("\n" + "=" * 40)
    print("💾 STEP 7: Save/Load Weights Test")
    print("=" * 40)
    
    weights_file = f"weights_h{HIDDEN_SIZE}_l{NUM_LAYERS}_b{BATCH_SIZE}.bin"
    
    # Save
    start_save = time.time()
    nn.save_weights(weights_file)
    save_time = time.time() - start_save
    print(f"   Saved to: {weights_file}")
    print(f"   Save time: {save_time*1000:.2f} ms")
    
    # Load into new network
    nn2 = analyzers.ParallelNeuralNetwork(40, HIDDEN_SIZE, 3, NUM_LAYERS)
    start_load = time.time()
    nn2.load_weights(weights_file)
    load_time = time.time() - start_load
    print(f"   Load time: {load_time*1000:.2f} ms")
    
    # Verify loaded weights work
    test_output2 = nn2.predict(test_input)
    matches = np.allclose(output, test_output2, atol=1e-5)
    print(f"   Weights verification: {'✅ PASSED' if matches else '❌ FAILED'}")
    
    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "=" * 80)
    print("📊 TEST SUMMARY")
    print("=" * 80)
    
    print(f"\n   Data Source: {data_source.upper()}")
    print(f"   Total Candles: {len(price_levels):,}")
    print(f"   Training Samples: {len(inputs):,}")
    print(f"   Training Time: {train_time:.2f}s")
    print(f"   Data Prep Time: {prep_time:.3f}s")
    print(f"   Total Time: {load_time + prep_time + train_time:.2f}s")
    
    print(f"\n   Architecture: 40 → {HIDDEN_SIZE}×{NUM_LAYERS} → 3")
    print(f"   Parameters: {HIDDEN_SIZE * 40 + (NUM_LAYERS-1) * HIDDEN_SIZE * HIDDEN_SIZE + HIDDEN_SIZE * 3 + sum([HIDDEN_SIZE] * (NUM_LAYERS+1)):,}")
    
    print(f"\n   Training Speed: {len(inputs) * EPOCHS / train_time:.0f} samples/sec")
    print(f"   Prediction Speed: {batch_size_pred / batch_time:.0f} samples/sec")
    
    if gil_stats:
        print(f"\n   GIL Release: {gil_stats['efficiency']:.1f}% efficiency")
    
    print("\n" + "=" * 80)
    print("✅ TEST COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    
    return {
        "train_time": train_time,
        "prep_time": prep_time,
        "samples": len(inputs),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "gil_efficiency": gil_stats['efficiency'] if gil_stats else None,
        "speed": len(inputs) * EPOCHS / train_time
    }

# ============================================================
# PARAMETER SWEEP TEST
# ============================================================

def run_parameter_sweep():
    """Test multiple configurations to find optimal settings"""
    
    print("\n" + "=" * 80)
    print("🔬 PARAMETER SWEEP TEST")
    print("=" * 80)
    
    # Different configurations to test
    configs = [
        # (batch_size, learning_rate, hidden_size, num_layers, epochs, samples)
        (32, 0.001, 128, 4, 20, 2000),
        (64, 0.001, 128, 4, 20, 2000),
        (128, 0.001, 128, 4, 20, 2000),
        (256, 0.001, 128, 4, 20, 2000),
        (512, 0.001, 128, 4, 20, 2000),
        (1024, 0.001, 128, 4, 20, 2000),
    ]
    
    results = []
    
    # Load data once
    print("\n📂 Loading data for sweep test...")
    if os.path.exists(BIN_PATH):
        price_levels, directions = load_bin_data_fast(BIN_PATH)
    else:
        price_levels = np.random.randint(50, 100, 100000).astype(np.uint8)
        directions = np.random.choice([-1, 0, 1], 100000).astype(np.int8)
    
    inputs, targets = prepare_training_data_vectorized(price_levels, directions)
    
    for batch_size, lr, hidden, layers, epochs, samples in configs:
        print(f"\n{'='*60}")
        print(f"Testing: batch={batch_size}, lr={lr}, hidden={hidden}, layers={layers}")
        print(f"{'='*60}")
        
        # Limit samples
        X = inputs[:samples]
        Y = targets[:samples]
        
        # Create and configure network
        nn = analyzers.ParallelNeuralNetwork(40, hidden, 3, layers)
        nn.set_batch_size(batch_size)
        nn.set_learning_rate(lr)
        
        # Train
        start = time.time()
        nn.train_parallel(X, Y, epochs=epochs)
        elapsed = time.time() - start
        
        results.append({
            "batch_size": batch_size,
            "learning_rate": lr,
            "hidden_size": hidden,
            "num_layers": layers,
            "epochs": epochs,
            "samples": samples,
            "time": elapsed,
            "speed": samples * epochs / elapsed
        })
    
    # Print summary
    print("\n" + "=" * 80)
    print("📊 PARAMETER SWEEP RESULTS")
    print("=" * 80)
    print(f"{'Batch':<8} {'LR':<8} {'Hidden':<8} {'Layers':<8} {'Time(s)':<10} {'Speed':<12}")
    print("-" * 60)
    
    for r in results:
        print(f"{r['batch_size']:<8} {r['learning_rate']:<8} {r['hidden_size']:<8} {r['num_layers']:<8} {r['time']:<10.2f} {r['speed']:<12.0f}")
    
    return results

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Complete Neural Network Test')
    parser.add_argument('--sweep', action='store_true', help='Run parameter sweep')
    parser.add_argument('--batch', type=int, help='Override batch size')
    parser.add_argument('--epochs', type=int, help='Override epochs')
    parser.add_argument('--hidden', type=int, help='Override hidden size')
    parser.add_argument('--layers', type=int, help='Override number of layers')
    parser.add_argument('--samples', type=int, help='Override sample limit')
    
    args = parser.parse_args()
    
    # Override configuration
    if args.batch:
        BATCH_SIZE = args.batch
    if args.epochs:
        EPOCHS = args.epochs
    if args.hidden:
        HIDDEN_SIZE = args.hidden
    if args.layers:
        NUM_LAYERS = args.layers
    if args.samples:
        SAMPLE_LIMIT = args.samples
    
    if args.sweep:
        run_parameter_sweep()
    else:
        run_full_test()