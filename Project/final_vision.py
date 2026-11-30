import cv2
import numpy as np

THRESHOLD = 60
MIN_AREA = 850
MIN_AREA_CIRCLE = 20
MIN_CELL_VALUE = 100
ROBOT_ID = 4

FREE = 0
OBSTACLE = 1
THYMIO = 2
FINISH = 3
MARGIN = 4

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

def detect_aruco(img):
    corners, ids, _ = detector.detectMarkers(img)
    results = []
    if ids is None:
        return results

    for marker_id, c in zip(ids.flatten(), corners):
        c = c.reshape(4, 2)                       
        center = c.mean(axis=0)
        front = (c[0] + c[1]) / 2                 
        back = (c[2] + c[3]) / 2                  
        theta = np.arctan2(front[1] - back[1], front[0] - back[0])
        results.append((int(marker_id), (int(center[0]), int(center[1])), np.degrees(theta), c))
    
    return results

def aruco_corners(img, ids=(0, 1, 2, 3)):
    corners, found_ids, _ = detector.detectMarkers(img)
    markers = {}
    if found_ids is not None:
        markers = {int(i): c.reshape(4, 2) for i, c in zip(found_ids.flatten(), corners)}
    if not all(i in markers for i in ids):
        return None, markers
    pts = np.array([markers[i].mean(axis=0) for i in ids], dtype="float32")
    
    return pts, markers

def warp_from_points(img, pts, size=None):
    tl, tr, br, bl = pts
    if size is None:
        width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    else:
        width, height = size
    dst = np.array([[0, 0], [width - 1, 0],
                    [width - 1, height - 1], [0, height - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(img, M, (width, height))
    
    return warped
    
def detect_obstacles(img):
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(img_gray, THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    
    analysis = cv2.connectedComponentsWithStats(thresh, 4, cv2.CV_32S)
    (totalLabels, label_ids, values, centroid) = analysis
    
    walls = np.zeros(thresh.shape, dtype="uint8")
    
    for i in range(1, totalLabels):
        area = values[i, cv2.CC_STAT_AREA]  

        if (area > MIN_AREA) :
            componentMask = (label_ids == i).astype("uint8") * 255
            walls = cv2.bitwise_or(walls, componentMask)
            
    return walls
    
def find_light(mask):
    contour, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contour:
        return None

    largest = max(contour, key=cv2.contourArea)
    
    if cv2.contourArea(largest) < MIN_AREA_CIRCLE:
        return None
    
    M = cv2.moments(largest)

    if M['m00'] == 0:
        return None
    
    cx = int(M['m10']/M['m00'])
    cy = int(M['m01']/M['m00'])

    return cx, cy

def detect_finish(img):
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    lower1 = np.array([0, 120, 70])
    upper1 = np.array([10, 255, 255])

    lower2 = np.array([170, 120, 70])
    upper2 = np.array([179, 255, 255])

    mask1 = cv2.inRange(img_hsv, lower1, upper1)
    mask2 = cv2.inRange(img_hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    finish_coord = find_light(mask)

    if finish_coord == None:
        return None

    return finish_coord

def detect_thymio(warped):
    corners, ids, _ = detector.detectMarkers(warped)
    if ids is None:
        return None
    
    for marker_id, c in zip(ids.flatten(), corners):
        if int(marker_id) == ROBOT_ID:
            c = c.reshape(4, 2)
            center = c.mean(axis=0)
            front = (c[0] + c[1]) / 2
            back = (c[2] + c[3]) / 2
            theta = np.arctan2(front[1] - back[1], front[0] - back[0])
            
            return (int(center[0]), int(center[1])), theta
    
    return None
    
def add_safety_margin(grid, margin):
    wall_mask = (grid == 1).astype(np.uint8)

    size = 2*margin + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    dilated = cv2.dilate(wall_mask, kernel)

    grid[(dilated == 1) & (grid == 0)] = MARGIN
    return grid

def to_grid_walls(walls, margin, rows, cols):
    grid = overlay = np.zeros((rows, cols), dtype=np.uint8)
    h, w = walls.shape
    
    for r in range(rows):
        for c in range(cols):
            y_start = int(r*h/rows)
            y_end   = int((r + 1)*h/rows)
            x_start = int(c*w/cols)
            x_end   = int((c + 1)*w/cols)
            
            cell = walls[y_start:y_end, x_start:x_end]
            if np.mean(cell) > MIN_CELL_VALUE:
                grid[r, c] = OBSTACLE 
            else:
                grid[r, c] = FREE

    grid = add_safety_margin(grid, margin=margin)
    
    return grid

def to_grid_pos(grid, thymio_coord, finish_coord, rows, cols, h, w):
    if thymio_coord != None:
        x_thymio, y_thymio = thymio_coord[0]
        
        c = int(x_thymio*cols/w)
        r = int(y_thymio*rows/h)
        c_end = int(c + 5*np.cos(thymio_coord[1]))
        r_end = int(r + 5*np.sin(thymio_coord[1]))
        
        grid[r, c] = THYMIO

    if finish_coord != None:
        x_finish, y_finish = finish_coord
        r = int(y_finish*rows/h)
        c = int(x_finish*cols/w)
        grid[r, c] = FINISH
    
    return grid