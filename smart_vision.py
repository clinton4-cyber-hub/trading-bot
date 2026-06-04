# smart_vision.py
import cv2
import numpy as np
import pygetwindow as gw
import mss
import time
import re
from paddleocr import PaddleOCR

class SmartVision:
    def __init__(self, window_keywords=["Innovative", "PocketOption", "Pocket Option"]):
        self.window_keywords = window_keywords
        self.sct = mss.mss()
        self.window = None
        self.window_rect = None
        self.ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        self.cache = {}

    def find_window(self, debug=True):
        """Find Pocket Option window by title or by active window scanning with debug output."""
        all_windows = gw.getAllWindows()

        if debug:
            print("\n=== Window Detection Debug ===")
            print(f"Looking for keywords: {self.window_keywords}")
            print(f"Total windows found: {len(all_windows)}")
            print("-" * 50)

        # First pass: exact keyword match
        for win in all_windows:
            if not win.title:
                continue
            title_lower = win.title.lower()
            for kw in self.window_keywords:
                kw_lower = kw.lower()
                if kw_lower in title_lower:
                    if debug:
                        print(f"✅ Found matching window: '{win.title}'")
                        print(f"   Position: ({win.left}, {win.top})")
                        print(f"   Size: {win.width}x{win.height}")
                    self.window = win
                    return True

        # Second pass: look for any browser window with trading-related terms
        trading_keywords = ["pocket", "option", "otc", "binary", "trade", "demo", "cabinet"]
        for win in all_windows:
            if not win.title:
                continue
            title_lower = win.title.lower()
            for kw in trading_keywords:
                if kw in title_lower:
                    if debug:
                        print(f"⚠️ Found partial match: '{win.title}' (keyword: {kw})")
                        print(f"   Position: ({win.left}, {win.top})")
                        print(f"   Size: {win.width}x{win.height}")
                    self.window = win
                    return True

        # Third pass: look for browser windows
        browser_keywords = ["chrome", "edge", "firefox", "brave", "chromium"]
        for win in all_windows:
            if not win.title:
                continue
            title_lower = win.title.lower()
            for browser in browser_keywords:
                if browser in title_lower:
                    if debug:
                        print(f"🌐 Found browser window: '{win.title}'")
                        print(f"   Position: ({win.left}, {win.top})")
                        print(f"   Size: {win.width}x{win.height}")
                    if not self.window:
                        self.window = win

        if debug and self.window:
            print(f"\n📌 Selected window: '{self.window.title}'")
            print("=" * 50)
        elif debug:
            print("\n❌ No Pocket Option window found!")
            print("   Please make sure Pocket Option is open in your browser.")
            print("   The window title should contain one of:", self.window_keywords)
            print("=" * 50)

        return self.window is not None

    def get_window_rect(self):
        """Get the current window position and size."""
        if not self.window:
            if not self.find_window():
                return None

        try:
            if self.window.isMinimized:
                self.window.restore()
            self.window.activate()
            time.sleep(0.3)
        except:
            pass

        # Refresh window info
        try:
            self.window = gw.getWindowsWithTitle(self.window.title)[0]
        except:
            pass

        self.window_rect = {
            "left": self.window.left,
            "top": self.window.top,
            "width": self.window.width,
            "height": self.window.height
        }
        return self.window_rect

    def diagnose_window(self):
        """Print all visible windows for debugging."""
        all_windows = gw.getAllWindows()
        print("\n=== ALL VISIBLE WINDOWS ===")
        for i, win in enumerate(all_windows):
            if win.title and win.visible:
                print(f"{i+1}. Title: '{win.title}'")
                print(f"   Position: ({win.left}, {win.top}) Size: {win.width}x{win.height}")
                print(f"   Minimized: {win.isMinimized}")
                print("-" * 40)
        return len(all_windows)

    def capture_full_window(self):
        """Capture the entire Pocket Option window."""
        if not self.window_rect:
            self.get_window_rect()
        if not self.window_rect:
            return None

        screenshot = self.sct.grab(self.window_rect)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    def capture_chart_area(self):
        """Capture only the chart area (where candles are drawn)."""
        if not self.window_rect:
            return None

        left = self.window_rect["left"] + int(self.window_rect["width"] * 0.15)
        top = self.window_rect["top"] + int(self.window_rect["height"] * 0.25)
        width = int(self.window_rect["width"] * 0.55)
        height = int(self.window_rect["height"] * 0.55)

        region = {"left": left, "top": top, "width": width, "height": height}
        screenshot = self.sct.grab(region)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    def _run_ocr(self, img):
        """Run PaddleOCR on an image and return results."""
        if img is None:
            return []

        if len(img.shape) == 3 and img.shape[2] == 3:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = img

        results = self.ocr.ocr(img_rgb, cls=True)

        if not results or not results[0]:
            return []

        flat = []
        for line in results[0]:
            if not line:
                continue
            bbox = line[0]
            text = line[1][0]
            confidence = line[1][1]

            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            cx = int(sum(xs) / 4)
            cy = int(sum(ys) / 4)
            w = int(max(xs) - min(xs))
            h = int(max(ys) - min(ys))

            flat.append({
                "text": text,
                "text_lower": text.lower(),
                "confidence": confidence,
                "cx": cx,
                "cy": cy,
                "w": w,
                "h": h
            })

        return flat

    def digitize_chart(self, img, segments_per_candle=20):
        """Convert chart image to price series and direction series."""
        if img is None:
            return [], []

        h, w = img.shape[:2]
        price_series = []
        direction_series = []

        step = max(1, w // (segments_per_candle * 10))
        for x in range(0, w, step):
            column = img[:, x]
            mid_y = h // 2
            pixel = column[mid_y]
            r, g, b = pixel

            if g > r and g > b:
                direction_series.append(1)
            elif r > g and r > b:
                direction_series.append(-1)
            else:
                direction_series.append(0)

            normalized_price = 1 - (mid_y / h)
            price_series.append(normalized_price)

        return price_series, direction_series

    def read_balance(self, img):
        """Read account balance from the full window image using PaddleOCR."""
        if img is None:
            return None

        h, w = img.shape[:2]
        top_right = img[20:int(h*0.15), int(w*0.7):w]

        scale = 2
        top_right = cv2.resize(top_right, (top_right.shape[1]*scale, top_right.shape[0]*scale))

        results = self._run_ocr(top_right)

        for item in results:
            text = item["text"]
            cleaned = re.sub(r'[^0-9.]', '', text)
            if cleaned and '.' in cleaned:
                try:
                    bal = float(cleaned)
                    if 10 <= bal <= 1000000:
                        return bal
                except:
                    pass
        return None

    def find_trade_buttons(self, img):
	    """Locate BUY and SELL button coordinates using PaddleOCR."""
	    if img is None:
	        return None, None
	
	    h, w = img.shape[:2]
	    # Expand search area to bottom 30% of screen
	    button_area = img[int(h*0.6):h, int(w*0.4):w]  # Wider area
	    
	    # Also try the right side only
	    button_area_right = img[int(h*0.7):h, int(w*0.7):w]
	    
	    scale = 2
	    button_area = cv2.resize(button_area, (button_area.shape[1]*scale, button_area.shape[0]*scale))
	    
	    results = self._run_ocr(button_area)
	    
	    print(f"DEBUG: Found {len(results)} text elements in button area")  # Debug output
	    
	    buy_coords = None
	    sell_coords = None
	
	    for item in results:
	        text_lower = item["text_lower"]
	        print(f"DEBUG: Text: '{text_lower}' at {item['cx']}, {item['cy']}")  # Debug output
	        if "buy" in text_lower or "call" in text_lower:
	            x = item["cx"] // scale + int(w*0.4)
	            y = item["cy"] // scale + int(h*0.6)
	            buy_coords = (x, y)
	            print(f"DEBUG: Found BUY at {buy_coords}")
	        elif "sell" in text_lower or "put" in text_lower:
	            x = item["cx"] // scale + int(w*0.4)
	            y = item["cy"] // scale + int(h*0.6)
	            sell_coords = (x, y)
	            print(f"DEBUG: Found SELL at {sell_coords}")
	
	    return buy_coords, sell_coords

    def find_amount_field(self, img):
        """Locate the amount input field using PaddleOCR."""
        if img is None:
            return None

        h, w = img.shape[:2]
        amount_area = img[int(h*0.7):h, int(w*0.35):int(w*0.65)]

        scale = 2
        amount_area = cv2.resize(amount_area, (amount_area.shape[1]*scale, amount_area.shape[0]*scale))

        results = self._run_ocr(amount_area)

        for item in results:
            if "amount" in item["text_lower"]:
                x = item["cx"] // scale + int(w*0.35)
                y = item["cy"] // scale + int(h*0.7)
                return (x, y)

        for item in results:
            if item["text"].replace('.', '').isdigit():
                x = item["cx"] // scale + int(w*0.35)
                y = item["cy"] // scale + int(h*0.7)
                return (x, y)

        return (int(w*0.5), int(h*0.85))

    def find_current_pair(self, img):
        """Find the currently selected OTC pair."""
        if img is None:
            return None

        h, w = img.shape[:2]
        top_area = img[20:int(h*0.12), int(w*0.05):int(w*0.4)]

        scale = 2
        top_area = cv2.resize(top_area, (top_area.shape[1]*scale, top_area.shape[0]*scale))

        results = self._run_ocr(top_area)

        for item in results:
            if "otc" in item["text_lower"]:
                return item["text"]

        return None

    def open_currency_dropdown(self):
        """Click on the current pair button to open dropdown."""
        if not self.window_rect:
            self.get_window_rect()

        x = self.window_rect["left"] + int(self.window_rect["width"] * 0.1)
        y = self.window_rect["top"] + int(self.window_rect["height"] * 0.07)

        self.click_at(x, y)
        time.sleep(0.8)
        return True

    def get_dropdown_otc_pairs(self):
        """Get all OTC pairs from the dropdown menu."""
        if not self.window_rect:
            return []

        left = self.window_rect["left"] + int(self.window_rect["width"] * 0.08)
        top = self.window_rect["top"] + int(self.window_rect["height"] * 0.12)
        width = int(self.window_rect["width"] * 0.25)
        height = int(self.window_rect["height"] * 0.6)

        region = {"left": left, "top": top, "width": width, "height": height}
        screenshot = self.sct.grab(region)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        scale = 2
        img = cv2.resize(img, (img.shape[1]*scale, img.shape[0]*scale))

        results = self._run_ocr(img)

        otc_pairs = []
        for item in results:
            text = item["text"]
            if "otc" in item["text_lower"]:
                x = item["cx"] // scale + left
                y = item["cy"] // scale + top
                otc_pairs.append({
                    "name": text,
                    "coords": (x, y)
                })

        return otc_pairs

    def select_pair(self, coords):
        """Click on a pair in the dropdown."""
        self.click_at(coords[0], coords[1])
        time.sleep(0.5)

    def close_dropdown(self):
        """Close the dropdown by clicking outside."""
        if not self.window_rect:
            return

        x = self.window_rect["left"] + int(self.window_rect["width"] * 0.5)
        y = self.window_rect["top"] + int(self.window_rect["height"] * 0.5)
        self.click_at(x, y)

    def click_at(self, x, y):
        """Click at coordinates using pyautogui."""
        import pyautogui
        pyautogui.click(x, y)

    def type_text(self, text, x, y):
        """Click at coordinates and type text."""
        import pyautogui
        pyautogui.click(x, y)
        pyautogui.hotkey('ctrl', 'a')
        pyautogui.press('delete')
        pyautogui.write(str(text), interval=0.05)