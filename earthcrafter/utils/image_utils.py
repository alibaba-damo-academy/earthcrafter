import cv2
import numpy as np
import torch

COLORS = [[0, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
          [128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0],
          [192, 0, 0], [64, 128, 0], [192, 128, 0], [64, 0, 128],
          [192, 0, 128], [64, 128, 128], [192, 128, 128], [0, 64, 0],
          [128, 64, 0], [0, 192, 0], [128, 192, 0], [0, 64, 128],
          [224, 5, 255], [235, 255, 7], [150, 5, 61], [61, 230, 250],
          [255, 8, 41], [31, 255, 0], [250, 10, 15], [0, 102, 200]]

CLASSES = ['agriculture filed', 'woodland', 'grassland', 'building', 'road', 'excavated land', 'bare land', 'water',
           'pavement', 'ship', 'storage tank', 'baseball diamond', 'tennis court', 'basketball court',
           'ground track field', 'bridge',
           'vehicle', 'helicopter', 'swimming pool', 'roundabout', 'soccer ball field', 'plane', 'harbor', 'greenhouse',
           'solar panel']


CLASSES_CN = ['种植土地', '林地', '草地', '房屋建筑', '道路', '人工裸地', '自然裸地', '水域', '硬化地表',
              '船', '油罐', '棒球场', '网球场', '篮球场', '田径场', '桥梁', '车辆', '直升机', '游泳池', '环岛',
              '足球场', '飞机', '码头', '温室大棚', '光伏板']


def map_to_img_axis(input_rect, input_shape):
    img_h, img_w = input_shape[0:2]

    tl_x = int(input_rect[0] * img_w + 0.5)
    tl_y = int(input_rect[1] * img_h + 0.5)

    br_x = int(input_rect[2] * img_w + 0.5)
    br_y = int(input_rect[3] * img_h + 0.5)
    return [tl_x, tl_y, br_x, br_y]


def watermark_mask(image_shape, mask_rect=(0.78125, 0.82407407, 0.91145833, 0.87962963)):
    mask_rect = map_to_img_axis(mask_rect, image_shape)
    # mask = np.ones((height, width), dtype=np.uint8)
    # mask[mask_rect[1]:mask_rect[3], mask_rect[0]:mask_rect[2]] = 0
    return mask_rect


def save_renders_to_video(images, output_path, fps=30):
    """
    Save rendered images as a video
    Args:
        images: (N, H, W, 3) tensor of images
        output_path: path to save the video
        fps: frames per second
    """
    # Convert images to numpy array and ensure proper format
    images = (images.cpu().numpy() * 255).astype(np.uint8)

    # Get video dimensions
    height, width, c = images[0].shape

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (int(width*c/3), height))

    # Write frames
    image_count = 0
    for image in images:
        out.write(image)
        image_count += 1

    # Release video writer
    out.release()

    print('Videos Save to: {}'.format(output_path))


def draw_semantics(input_semantics):
    semantics = input_semantics.squeeze(-1)
    semantic_rgb = torch.stack([semantics, semantics, semantics], dim=-1).to(input_semantics) * 0
    for cur_sem_id in range(len(CLASSES)):
        semantic_rgb[cur_sem_id == semantics, :] = torch.from_numpy(np.array(COLORS[cur_sem_id])).to(semantic_rgb)
    return semantic_rgb

def resize_height_to_360(input_image, target_height=360):
    h, w, c = input_image.shape
    new_w = int(target_height / h * w)
    new_image = input_image.unsqueeze(0).permute(0, 3, 1, 2)
    new_image = torch.nn.functional.interpolate(new_image, size=(target_height, new_w))
    # new_image = new_image[0].permute(1, 2, 0)
    return new_image