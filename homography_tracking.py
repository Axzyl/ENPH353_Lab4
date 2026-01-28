import cv2
import numpy as np

# -------------------------------
# Global / cached target objects
# -------------------------------
_sift = None
_flann = None
_kp_t = None
_des_t = None
_target_shape = None  # (h, w)


def init(target_path="leopard.jpeg"):
    """
    Initialize SIFT features for the target image.
    Call this ONCE at startup.
    """
    global _sift, _flann, _kp_t, _des_t, _target_shape

    target_gray = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE)
    if target_gray is None:
        raise FileNotFoundError(f"Could not read target image: {target_path}")

    _target_shape = target_gray.shape[:2]  # (h, w)

    # SIFT
    _sift = cv2.SIFT_create()
    _kp_t, _des_t = _sift.detectAndCompute(target_gray, None)

    if _des_t is None:
        raise RuntimeError("SIFT failed to find descriptors in target image.")

    # FLANN matcher (KDTree for SIFT)
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    _flann = cv2.FlannBasedMatcher(index_params, search_params)


def sift_ransac_homography(
    test_rgb: np.ndarray,
    ratio_thresh: float = 0.75,
    ransac_reproj_thresh: float = 5.0,
    min_inliers: int = 15
):
    """
    Args:
        test_rgb: RGB image (cv2 image, HxWx3)
    Returns:
        bbox: np.ndarray of shape (4, 2) with projected target corners
        H: 3x3 homography matrix
        inliers: number of RANSAC inliers
    """
    if _sift is None or _des_t is None:
        raise RuntimeError("init() must be called before sift_ransac_homography().")

    # Convert to grayscale
    test_gray = cv2.cvtColor(test_rgb, cv2.COLOR_BGR2GRAY)

    # Compute SIFT on test image
    kp_s, des_s = _sift.detectAndCompute(test_gray, None)
    if des_s is None:
        raise RuntimeError("SIFT failed to find descriptors in test image.")

    # KNN matching
    knn_matches = _flann.knnMatch(_des_t, des_s, k=2)

    # Lowe's ratio test
    good = []
    for m, n in knn_matches:
        if m.distance < ratio_thresh * n.distance:
            good.append(m)

    if len(good) < 4:
        raise RuntimeError(
            f"Not enough good matches for homography: {len(good)} (need >= 4)"
        )

    # Build point sets
    src_pts = np.float32([_kp_t[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_s[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    # RANSAC homography
    H, mask = cv2.findHomography(
        src_pts, dst_pts, cv2.RANSAC, ransac_reproj_thresh
    )

    if H is None or mask is None:
        raise RuntimeError("Homography estimation failed.")

    inliers = int(mask.sum())
    if inliers < min_inliers:
        raise RuntimeError(
            f"Homography found, but too few inliers: {inliers} (< {min_inliers})"
        )

    # Project target bounding box
    h, w = _target_shape
    corners = np.float32([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ]).reshape(-1, 1, 2)

    projected = cv2.perspectiveTransform(corners, H)
    bbox = projected.reshape(4, 2)

    return bbox, H, inliers

def draw_bounding_box(frame):
    try:
        bbox, H, inliers = sift_ransac_homography(frame)

        vis = frame.copy()
        cv2.polylines(vis, [bbox.astype(int)], True, (0, 255, 0), 3)
        return vis
    except:
        return frame