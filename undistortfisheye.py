import cv2
import numpy as np
import os

def panorama_to_top_view(panorama, output_size=800, zoom=1.0):
    """
    Преобразует панорамное изображение в вид сверху, используя нижнюю полусферу
    """
    h, w = panorama.shape[:2]
    output = np.zeros((output_size, output_size, 3), dtype=np.uint8)
    
    center = output_size // 2
    max_radius = center
    effective_radius = max_radius / zoom
    
    for y_out in range(output_size):
        for x_out in range(output_size):
            dx = x_out - center
            dy = y_out - center
            radius = np.sqrt(dx**2 + dy**2)
            
            if radius > effective_radius:
                continue
                
            r = radius / effective_radius
            theta = np.arctan2(dy, dx)
            
            phi = np.pi - r * np.pi/2  # От 180° (южный полюс) до 90° (экватор)
            
            x_pano = (theta / (2 * np.pi) * w + w/2)
            y_pano = (phi / np.pi) * h
            
            x_pano = x_pano % w
            
            if 0 <= x_pano < w and 0 <= y_pano < h:
                output[y_out, x_out] = cv2.remap(panorama,
                                                np.array([[x_pano]], dtype=np.float32),
                                                np.array([[y_pano]], dtype=np.float32),
                                                cv2.INTER_LINEAR)[0,0]
    return output

def undistort_fisheye_image(img, K, D, balance=1.0, scaleFactor=1.0):
    """
    Корректирует дисторсию fisheye изображения в памяти
    """
    try:
        h, w = img.shape[:2]
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, (w, h), np.eye(3), balance=balance)
        new_K[:2, :] *= scaleFactor
        
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), new_K, (w, h), cv2.CV_16SC2)
        
        return cv2.remap(img, map1, map2, 
                        cv2.INTER_LINEAR, 
                        borderMode=cv2.BORDER_CONSTANT)
    
    except Exception as e:
        print(f"Ошибка коррекции дисторсии: {str(e)}")
        return None

if __name__ == "__main__":
    # Параметры коррекции дисторсии
    K = np.array([[500, 0, 512],
                [0, 500, 512],
                [0, 0, 1]], dtype=np.float32)
    
    D = np.array([[-0.1, 0.0, 0.001,-0.002]], dtype=np.float32)

    # 1. Загрузка панорамы
    panorama_path = "/Users/egormakarenkov/Documents/Python/panorama_to_topview/panorama.jpg"
    if not os.path.exists(panorama_path):
        print(f"Ошибка: файл {panorama_path} не найден!")
        exit()
        
    panorama = cv2.imread(panorama_path)
    if panorama is None:
        print("Ошибка загрузки панорамы!")
        exit()

    # 2. Преобразование в вид сверху
    print("Создание вида сверху...")
    top_view = panorama_to_top_view(panorama, 
                                   output_size=1024, 
                                   zoom=0.9)

    # 3. Коррекция дисторсии
    print("Коррекция дисторсии...")
    result = undistort_fisheye_image(top_view, K, D)
    
    if result is None:
        print("Не удалось выполнить коррекцию дисторсии!")
        exit()

    # 4. Сохранение и показ результатов
    cv2.imwrite("final_result.jpg", result)
    
    # Опциональный показ изображений
    cv2.imshow("Top View", top_view)
    cv2.imshow("Final Result", result)
    print("Нажмите любую клавишу для выхода...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()