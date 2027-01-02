import cv2  # openCVライブラリのインポート
import numpy as np  # numpyライブラリのインポート
from cv2 import aruco, imread, imwrite

##　↓↓↓↓↓↓↓inRangeWrap, calc_centroidは変更しないでください↓↓↓↓↓↓
# inRangeを色相が0付近や180付近の色へ対応する形へ修正
def inRangeWrap(hsv, lower, upper):
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv, lower, upper)
    else:
        # 180をまたぐ場合
        lower1 = np.array([0, lower[1], lower[2]])
        upper1 = np.array([upper[0], upper[1], upper[2]])
        lower2 = lower
        upper2 = np.array([179, upper[1], upper[2]])
        return cv2.bitwise_or(
            cv2.inRange(hsv, lower1, upper1),
            cv2.inRange(hsv, lower2, upper2)
        )
    
def calc_centroid(mask):
    M = cv2.moments(mask)
    if M["m00"] != 0:
        # 重心座標を計算SS
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        s = np.count_nonzero(mask)/(mask.shape[0]*mask.shape[1])
        return cx, cy, s
    else:
        return None   
##　↑↑↑↑↑↑↑inRangeWrap, calc_centroidは変更しないでください↑↑↑↑↑↑↑

def d_orange(img):
    # 画像の読み込み
    draw_img = img.copy() # 元データを書き換えないようにコピーを作成
    # HSVに変換（色指定はRGBよりHSVの方が扱いやすい）
    hsv_img = cv2.cvtColor(draw_img, cv2.COLOR_BGR2HSV)

    # HSV空間での抽出範囲
    ## ボール
    lower = np.array([4, 150, 0]) # 色相, 彩度, 明度 の下限
    upper = np.array([8, 255, 255]) # 色相, 彩度, 明度 の上限

    # 指定範囲に入る画素を抽出（白が該当部分）
    mask = inRangeWrap(hsv_img, lower, upper)
    
    try:
        x, y, s = calc_centroid(mask)
        print(f"{s=}")
        return x, y
    except TypeError:
        return None

def d_red(img):
    # 画像の読み込み
        draw_img = img.copy() # 元データを書き換えないようにコピーを作成
        # HSVに変換（色指定はRGBよりHSVの方が扱いやすい）
        hsv_img = cv2.cvtColor(draw_img, cv2.COLOR_BGR2HSV)
    
        # HSV空間での抽出範囲
        ## ボール
        lower = np.array([160, 0, 0]) # 色相, 彩度, 明度 の下限
        upper = np.array([20, 255, 255]) # 色相, 彩度, 明度 の上限
    
        # 指定範囲に入る画素を抽出（白が該当部分）
        mask = inRangeWrap(hsv_img, lower, upper)
        
        try:
            x, y, s = calc_centroid(mask)
            print(f"{s=}")
            return x, y
        except TypeError:
            return None

def d_blue(img):
    # 自作する際は、下の"pass"を消して記述すること
    pass

def d_green(img):
    # 画像の読み込み
    draw_img = img.copy() # 元データを書き換えないようにコピーを作成
    # HSVに変換（色指定はRGBよりHSVの方が扱いやすい）
    hsv_img = cv2.cvtColor(draw_img, cv2.COLOR_BGR2HSV)

    # HSV空間での抽出範囲
    lower = np.array([55, 55, 50])   # 色相, 彩度, 明度 の下限
    upper = np.array([75, 255, 200]) # 色相, 彩度, 明度 の上限

    # 指定範囲に入る画素を抽出（白が該当部分）
    mask = inRangeWrap(hsv_img, lower, upper)

    # ★ここが抜けていました！重心座標を計算して返す処理
    try:
        x, y, s = calc_centroid(mask)
        print(f"{s=}")
        return x, y
    except TypeError:
        return None
        
def d_circle(img):
    # 画像読み込み
    draw_img = img.copy()

    # 前処理（グレースケール＋ぼかし）
    gray = cv2.cvtColor(draw_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)  # ノイズ低減

    # 円検出（HoughCircles）
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=30,
        param1=100, param2=50,   
        minRadius=10, maxRadius=40  
    )
    # マスク作成（検出円を塗りつぶし）
    mask = np.zeros(gray.shape, dtype=np.uint8)
    if circles is not None:
        circles = np.round(circles[0]).astype(int)
        for x, y, r in circles:
            cv2.circle(mask, (x, y), r, 255, -1)     # マスク（白塗り）
            break

    x, y, s = calc_centroid(mask)
    print(f"{s=}")
    if x and y:
        return x, y
    else:
        return None


#演習用追加分

import os
import threading
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    return float(val) if val is not None and val != "" else default


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    return int(val) if val is not None and val != "" else default


class _CokeColorBridgeClient(Node):
    def __init__(self):
        super().__init__("my_dtcs_coke_color_client")
        self.center_topic = os.getenv("COKE_CENTER_TOPIC", "/coke_can/center_px")
        self.image_topic = os.getenv("CAMERA_COLOR_TOPIC", "/camera/color/image_raw")
        self.target_frame = os.getenv("ROBOT_BASE_FRAME", "base_link")

        self.latest_center = None
        self.bridge = CvBridge()

        self.create_subscription(PointStamped, self.center_topic, self._on_center, 10)
        self.create_subscription(Image, self.image_topic, self._on_image_fallback, 5)

    def _on_center(self, msg: PointStamped):
        self.latest_center = (float(msg.point.x), float(msg.point.y), float(msg.point.z))

    def _on_image_fallback(self, msg: Image):
        # /coke_can/center_px が未配信の場合のフォールバック用HSV検出
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        s_min = _env_int("COKE_HSV_S_MIN", 60)
        v_min = _env_int("COKE_HSV_V_MIN", 35)
        h1_max = _env_int("COKE_HSV_H1_MAX", 12)
        h2_min = _env_int("COKE_HSV_H2_MIN", 168)

        m1 = cv2.inRange(hsv, np.array([0, s_min, v_min]), np.array([h1_max, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([h2_min, s_min, v_min]), np.array([179, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_area = _env_float("COKE_MIN_AREA_PX", 250.0)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < best_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w == 0 or not (1.1 <= (h / float(w)) <= 4.5):
                continue
            best_area = area
            best = (x + w / 2.0, y + h / 2.0, area)

        if best is not None:
            self.latest_center = best


_CLIENT_LOCK = threading.Lock()
_CLIENT_NODE = None


def _get_client() -> _CokeColorBridgeClient:
    global _CLIENT_NODE
    with _CLIENT_LOCK:
        if not rclpy.ok():
            rclpy.init()
        if _CLIENT_NODE is None:
            _CLIENT_NODE = _CokeColorBridgeClient()
        rclpy.spin_once(_CLIENT_NODE, timeout_sec=0.05)
        return _CLIENT_NODE


def d_coke_color(frame=None, **kwargs):
    """
    cm1 SetDetector から呼び出すラッパー。
    検出時は (cx, cy, area) を返し、未発見時は None を返して BT 側の探索・失敗判定へ渡す。
    """
    client = _get_client()
    return client.latest_center