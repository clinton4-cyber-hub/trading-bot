# candle_grid_detector_refined.py
# REFINED GRID-BASED CANDLE DETECTOR
# Speed-optimized version with fast_mode flag
# Original accurate detection preserved

import cv2
import numpy as np
import pygetwindow as gw
import mss
import os
import csv
import time
import matplotlib.pyplot as plt
from datetime import datetime

class KalmanFilter:
    def __init__(self, process_noise=0.01, measurement_noise=0.1):
        self.x = 0
        self.p = 1
        self.q = process_noise
        self.r = measurement_noise
    
    def update(self, measurement):
        self.p = self.p + self.q
        k = self.p / (self.p + self.r)
        self.x = self.x + k * (measurement - self.x)
        self.p = (1 - k) * self.p
        return self.x

class CandleGridDetectorRefined:
    def __init__(self, debug_dir="candle_debug", num_price_levels=120):
        self.sct = mss.MSS()
        self.window = None
        self.window_rect = None
        self.chart_region = None
        self.debug_dir = debug_dir
        self.num_price_levels = num_price_levels
        os.makedirs(debug_dir, exist_ok=True)
        
        self.candles = []
        self.num_candles = 150
        self.kalman = KalmanFilter(process_noise=0.002, measurement_noise=0.02)
    
    def find_window(self, max_attempts=10):
        """Find Pocket Option window."""
        print("\n" + "=" * 60)
        print("STEP 1: Finding Pocket Option Window")
        print("=" * 60)
        
        for attempt in range(1, max_attempts + 1):
            try:
                all_windows = gw.getAllWindows()
                for win in all_windows:
                    if not win.title:
                        continue
                    title_lower = win.title.lower()
                    keywords = ["innovative", "pocket", "option", "demo", "trading"]
                    for kw in keywords:
                        if kw in title_lower:
                            self.window = win
                            print(f"✅ Found window: '{win.title}'")
                            print(f"   Position: ({win.left}, {win.top})")
                            print(f"   Size: {win.width}x{win.height}")
                            return True
                time.sleep(0.5)
            except:
                pass
        print("❌ Window not found")
        return False
    
    def get_window_rect(self):
        print("\n" + "=" * 60)
        print("STEP 2: Getting Window Rectangle")
        print("=" * 60)
        
        if not self.window:
            return None
        try:
            if self.window.isMinimized:
                self.window.restore()
            self.window.activate()
            time.sleep(0.2)
            self.window_rect = {
                "left": self.window.left,
                "top": self.window.top,
                "width": self.window.width,
                "height": self.window.height
            }
            print(f"✅ Window: {self.window_rect['width']}x{self.window_rect['height']}")
            return self.window_rect
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    def detect_chart_area(self):
        print("\n" + "=" * 60)
        print("STEP 3: Detecting Chart Area")
        print("=" * 60)
        
        if not self.window_rect:
            return None
        
        left_percent = 0.07
        top_percent = 0.25
        width_percent = 0.31
        height_percent = 0.70
        
        self.chart_region = {
            "left": self.window_rect["left"] + int(self.window_rect["width"] * left_percent),
            "top": self.window_rect["top"] + int(self.window_rect["height"] * top_percent),
            "width": int(self.window_rect["width"] * width_percent),
            "height": int(self.window_rect["height"] * height_percent)
        }
        print(f"✅ Chart area: {self.chart_region['width']}x{self.chart_region['height']}")
        return self.chart_region
    
    def capture_chart(self):
        print("\n" + "=" * 60)
        print("STEP 4: Capturing Chart")
        print("=" * 60)
        
        if not self.chart_region:
            return None
        
        screenshot = self.sct.grab(self.chart_region)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        print(f"✅ Captured: {img.shape[1]}x{img.shape[0]}")
        return img
    
    def detect_cell_color_adaptive(self, cell, img_mean_brightness):
        """Adaptive color detection based on image brightness."""
        if cell.size == 0:
            return "NEUTRAL", 0
        
        avg_b = np.mean(cell[:, :, 0])
        avg_g = np.mean(cell[:, :, 1])
        avg_r = np.mean(cell[:, :, 2])
        
        threshold = max(1, img_mean_brightness * 0.01)
        
        green_dominance = avg_g - max(avg_r, avg_b)
        red_dominance = avg_r - max(avg_g, avg_b)
        
        if green_dominance > threshold:
            return "GREEN", green_dominance
        elif red_dominance > threshold:
            return "RED", red_dominance
        else:
            return "NEUTRAL", 0
    
    def detect_candles_subpixel(self, img):
        """Detect candles with sub-pixel precision."""
        print("\n" + "=" * 60)
        print("STEP 5: Detecting Candles (Sub-Pixel Precision)")
        print("=" * 60)
        
        height, width = img.shape[:2]
        img_mean_brightness = np.mean(img) / 255.0
        
        h_step = height / self.num_price_levels
        v_step = width / self.num_candles
        
        candles = []
        
        for i in range(self.num_candles):
            x_start = int(i * v_step)
            x_end = int((i + 1) * v_step)
            
            # Sub-pixel detection
            green_intensity = np.zeros(self.num_price_levels)
            red_intensity = np.zeros(self.num_price_levels)
            
            for y in range(height):
                level_idx = int(y / h_step)
                if level_idx >= self.num_price_levels:
                    level_idx = self.num_price_levels - 1
                
                for x in range(x_start, x_end):
                    b, g, r = img[y, x]
                    
                    if g > r + 5 and g > b + 5:
                        green_intensity[level_idx] += 1
                    elif r > g + 5 and r > b + 5:
                        red_intensity[level_idx] += 1
            
            # Find highest green and lowest red
            highest_green = -1
            lowest_red = self.num_price_levels
            
            for y in range(self.num_price_levels):
                if green_intensity[y] > 0 and y > highest_green:
                    highest_green = y
                if red_intensity[y] > 0 and y < lowest_red:
                    lowest_red = y
            
            # Sub-pixel interpolation
            price_level = self.num_price_levels // 2
            direction = 0
            color = "NEUTRAL"
            
            if highest_green >= 0:
                # Interpolate green
                if highest_green > 0 and highest_green < self.num_price_levels - 1:
                    g_prev = green_intensity[highest_green - 1]
                    g_next = green_intensity[highest_green + 1]
                    g_curr = green_intensity[highest_green]
                    
                    if g_prev + g_curr + g_next > 0:
                        sub_pixel = (highest_green - 1) * g_prev + highest_green * g_curr + (highest_green + 1) * g_next
                        sub_pixel /= (g_prev + g_curr + g_next)
                        price_level = self.num_price_levels - sub_pixel
                        direction = 1
                        color = "GREEN"
                else:
                    price_level = self.num_price_levels - highest_green
                    direction = 1
                    color = "GREEN"
            
            if lowest_red < self.num_price_levels and direction == 0:
                # Interpolate red
                if lowest_red > 0 and lowest_red < self.num_price_levels - 1:
                    r_prev = red_intensity[lowest_red - 1]
                    r_next = red_intensity[lowest_red + 1]
                    r_curr = red_intensity[lowest_red]
                    
                    if r_prev + r_curr + r_next > 0:
                        sub_pixel = (lowest_red - 1) * r_prev + lowest_red * r_curr + (lowest_red + 1) * r_next
                        sub_pixel /= (r_prev + r_curr + r_next)
                        price_level = self.num_price_levels - sub_pixel + 1
                        direction = -1
                        color = "RED"
                else:
                    price_level = self.num_price_levels - lowest_red + 1
                    direction = -1
                    color = "RED"
            
            # Use previous direction if no color detected
            if direction == 0 and i > 0:
                direction = candles[-1]["direction"]
                color = candles[-1]["color"]
                price_level = candles[-1]["price_level"]
            
            price_level = max(1, min(self.num_price_levels, int(price_level)))
            
            candles.append({
                "index": i + 1,
                "direction": direction,
                "color": color,
                "price_level": price_level
            })
            
            if (i + 1) % 20 == 0:
                print(f"   Processed {i + 1} candles...")
        
        print(f"✅ Detected {len(candles)} candles")
        greens = sum(1 for c in candles if c["direction"] == 1)
        reds = sum(1 for c in candles if c["direction"] == -1)
        print(f"   GREEN (BUY): {greens}")
        print(f"   RED (SELL): {reds}")
        
        return candles
    
    def smooth_with_kalman(self, price_levels):
        """Smooth price levels using Kalman filter."""
        kf = KalmanFilter(process_noise=0.005, measurement_noise=0.3)
        smoothed = []
        
        for level in price_levels:
            smoothed_level = kf.update(level)
            smoothed.append(int(smoothed_level))
        
        return smoothed
    
    def generate_full_visual(self, img):
        """Generate full visual output."""
        print("\n" + "=" * 60)
        print("STEP 6: Generating Full Visual Output")
        print("=" * 60)
        
        if img is None or not self.candles:
            return None
        
        # Apply Kalman smoothing for the visual
        price_levels = [c["price_level"] for c in self.candles]
        smoothed_levels = self.smooth_with_kalman(price_levels)
        
        # Update candles with smoothed levels for display
        for i, candle in enumerate(self.candles):
            candle["price_level"] = smoothed_levels[i]
        
        height, width = img.shape[:2]
        
        fig = plt.figure(figsize=(16, 10))
        
        # 1. Chart with grid overlay
        ax1 = plt.subplot(2, 2, 1)
        ax1.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        h_step = height / self.num_price_levels
        v_step = width / self.num_candles
        
        for y in range(0, self.num_price_levels, 10):
            y_pos = int(y * h_step)
            ax1.axhline(y=y_pos, color='white', alpha=0.2, linewidth=0.5)
        
        for i in range(self.num_candles + 1):
            x_pos = int(i * v_step)
            ax1.axvline(x=x_pos, color='white', alpha=0.2, linewidth=0.5)
        
        for i, candle in enumerate(self.candles):
            x_center = (i + 0.5) * v_step
            y_pos = height - 20
            
            if candle["direction"] == 1:
                ax1.text(x_center, y_pos, 'B', color='green', fontsize=8, weight='bold',
                        bbox=dict(boxstyle='circle', facecolor='lightgreen', alpha=0.7))
            elif candle["direction"] == -1:
                ax1.text(x_center, y_pos, 'S', color='red', fontsize=8, weight='bold',
                        bbox=dict(boxstyle='circle', facecolor='lightcoral', alpha=0.7))
        
        ax1.set_title('Chart with Grid Overlay (B=Buy, S=Sell)')
        ax1.axis('off')
        
        # 2. Price level sequence (Kalman smoothed)
        ax2 = plt.subplot(2, 2, 2)
        
        indices = [c["index"] for c in self.candles]
        levels = [c["price_level"] for c in self.candles]
        directions = [c["direction"] for c in self.candles]
        
        for i in range(1, len(levels)):
            color = 'green' if directions[i] == 1 else 'red' if directions[i] == -1 else 'gray'
            ax2.plot([i-1, i], [levels[i-1], levels[i]], color=color, linewidth=1.5, alpha=0.8)
        
        for i, (idx, level, direction) in enumerate(zip(indices, levels, directions)):
            color = 'green' if direction == 1 else 'red' if direction == -1 else 'gray'
            marker = '^' if direction == 1 else 'v' if direction == -1 else 'o'
            ax2.scatter(i, level, color=color, s=30, marker=marker, zorder=5, edgecolors='black', linewidth=0.5)
        
        ax2.set_xlabel('Candle Index')
        ax2.set_ylabel(f'Price Level (1-{self.num_price_levels})')
        ax2.set_title('Price Level Sequence (Kalman Smoothed)')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(1, self.num_price_levels)
        
        # 3. Recent signals table
        ax3 = plt.subplot(2, 2, 3)
        ax3.axis('tight')
        ax3.axis('off')
        
        recent = self.candles[-20:] if len(self.candles) > 20 else self.candles
        table_data = [[c["index"], "BUY" if c["direction"] == 1 else "SELL" if c["direction"] == -1 else "NEUTRAL", c["color"], c["price_level"]] for c in recent]
        columns = ['Index', 'Signal', 'Color', 'Level']
        table = ax3.table(cellText=table_data, colLabels=columns, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        
        for i, row in enumerate(table_data):
            color = 'lightgreen' if row[1] == 'BUY' else 'lightcoral' if row[1] == 'SELL' else 'lightgray'
            for j in range(len(columns)):
                table[(i+1, j)].set_facecolor(color)
        
        ax3.set_title('Recent Signals (Last 20 Candles)')
        
        # 4. Statistics summary
        ax4 = plt.subplot(2, 2, 4)
        ax4.axis('tight')
        ax4.axis('off')
        
        total = len(self.candles)
        buys = sum(1 for c in self.candles if c["direction"] == 1)
        sells = sum(1 for c in self.candles if c["direction"] == -1)
        levels_list = [c["price_level"] for c in self.candles]
        
        stats_text = f"""
        📊 TRADING STATISTICS
        ─────────────────────────────────────────
        Total Candles:        {total}
        BUY Signals:          {buys} ({buys/total*100:.1f}%)
        SELL Signals:         {sells} ({sells/total*100:.1f}%)
        ─────────────────────────────────────────
        Start Level:          {levels_list[0] if levels_list else 0}
        Current Level:        {levels_list[-1] if levels_list else 0}
        Max Level:            {max(levels_list) if levels_list else 0}
        Min Level:            {min(levels_list) if levels_list else 0}
        ─────────────────────────────────────────
        """
        
        ax4.text(0.1, 0.5, stats_text, transform=ax4.transAxes, fontsize=10,
                verticalalignment='center', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        ax4.set_title('Statistics Summary')
        
        plt.suptitle(f'REFINED CANDLE GRID ANALYSIS - {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        plt.tight_layout()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_path = os.path.join(self.debug_dir, f"refined_analysis_{timestamp}.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Refined analysis plot saved: {plot_path}")
        return plot_path
    
    def export_to_csv(self, filename="candle_signals.csv"):
        """Export to CSV."""
        if not self.candles:
            return None
        
        filepath = os.path.join(os.getcwd(), filename)
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['index', 'direction', 'signal', 'color', 'price_level', 'level_change'])
            
            for i, candle in enumerate(self.candles):
                signal = "BUY" if candle["direction"] == 1 else "SELL" if candle["direction"] == -1 else "NEUTRAL"
                if i > 0:
                    change = candle["price_level"] - self.candles[i-1]["price_level"]
                    change_str = f"{change:+d}"
                else:
                    change_str = "0"
                
                writer.writerow([candle["index"], candle["direction"], signal, candle["color"], candle["price_level"], change_str])
        
        print(f"✅ CSV saved: {filepath}")
        return filepath
    
    def scan_and_export(self, fast_mode=False):
        """
        Run complete scanning process.
        - fast_mode=True:  Skip visual generation (returns CSV only)
        - fast_mode=False: Generate full visual (slower but detailed)
        """
        print("\n" + "#" * 60)
        print("# REFINED GRID-BASED CANDLE DETECTOR")
        print("#" * 60)
        
        start_total = time.time()
        
        if not self.find_window():
            return {"success": False, "error": "Window not found"}
        
        if not self.get_window_rect():
            return {"success": False, "error": "Could not get window rect"}
        
        if not self.detect_chart_area():
            return {"success": False, "error": "Could not detect chart area"}
        
        img = self.capture_chart()
        if img is None:
            return {"success": False, "error": "Could not capture chart"}
        
        self.candles = self.detect_candles_subpixel(img)
        
        if len(self.candles) == 0:
            return {"success": False, "error": "No candles detected"}
        
        csv_path = self.export_to_csv()
        
        # Generate visual only if not in fast mode
        plot_path = None
        if not fast_mode:
            plot_path = self.generate_full_visual(img)
        
        total = len(self.candles)
        buys = sum(1 for c in self.candles if c["direction"] == 1)
        sells = sum(1 for c in self.candles if c["direction"] == -1)
        
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"✅ Detected {total} candles in {time.time() - start_total:.2f}s")
        print(f"   BUY signals:  {buys} ({buys/total*100:.1f}%)")
        print(f"   SELL signals: {sells} ({sells/total*100:.1f}%)")
        print(f"   CSV saved: {csv_path}")
        if plot_path:
            print(f"   Visual output: {plot_path}")
        else:
            print("   (Visual output skipped - fast mode)")
        
        return {
            "success": True,
            "total_candles": total,
            "buy_signals": buys,
            "sell_signals": sells,
            "csv_path": csv_path,
            "plot_path": plot_path,
            "data": self.candles
        }


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Candle Grid Detector')
    parser.add_argument('--fast', action='store_true', help='Fast mode (no visual)')
    args = parser.parse_args()
    
    detector = CandleGridDetectorRefined()
    result = detector.scan_and_export(fast_mode=args.fast)
    
    if result["success"]:
        print(f"\n✅ Done! Detected {result['total_candles']} candles")
    else:
        print(f"\n❌ Failed: {result['error']}")