
import json
import subprocess
import numpy as np
from vo.config import img_h, img_w, img_scale
from vo.geometry import scale_intrinsics
from vo.data import load_rgb, to_model_size

crop_4_3 = 'crop=min(iw\\,ih*4/3):min(iw\\,ih*4/3)*3/4'

def video_info(video_path):
    # upright width height and frame rate of a video
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
           'stream=width,height,avg_frame_rate:stream_tags=rotate:stream_side_data=rotation', '-of', 'json', str(video_path)]
    st = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)['streams'][0]
    rot = int(st.get('tags', {}).get('rotate', 0)) or int(next((d['rotation'] for d in st.get('side_data_list', []) if 'rotation' in d), 0))
    w, h = (st['height'], st['width']) if abs(rot) % 180 == 90 else (st['width'], st['height'])
    num, den = st['avg_frame_rate'].split('/')
    return w, h, float(num) / float(den)

def extract_frames(video_path, frames_dir, step):
    # turns upright keeps every step frame crops the center to 4:3 and resizes to the model size
    if frames_dir.exists():
        return
    frames_dir.mkdir(parents=True)
    vf = f"select='not(mod(n\\,{step}))',{crop_4_3},scale={img_w}:{img_h}"
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video_path), '-vf', vf, '-vsync', 'vfr', '-q:v', '2', str(frames_dir / '%05d.jpg')], check=True)

def phone_intrinsics(focal_35mm, width_px, height_px):
    # phone intrinsics from its 35 mm equivalent focal length
    fx_full = max(width_px, height_px) * focal_35mm / (0.8 * 43.27)
    fx_model = fx_full * img_w / min(width_px, height_px * 4 / 3)
    return np.array([[fx_model, 0, (img_w-1)/2], [0, fx_model, (img_h-1)/2], [0, 0, 1]])

class VideoSequence:
    def __init__(self, frames_dir, k_model):
        self.images = sorted(frames_dir.glob('*.jpg'))
        self.K = scale_intrinsics(k_model, 1 / img_scale)
        self.T_w_c = np.tile(np.eye(4), (len(self.images), 1, 1))

    def __len__(self):
        return len(self.images)

    def image(self, i):
        return to_model_size(load_rgb(self.images[i]))
