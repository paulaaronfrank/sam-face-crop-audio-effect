# 🎭 SAM Face Crop Audio Effect

A **100% vibe-coded** Flask web application that creates interactive face avatars with voice-responsive visual feedback. This is a **proof of concept** built for fun and experimentation. The app uses your webcam to capture photos, applies face segmentation using Segment Anything Model (SAM), and responds to your voice with animated visual effects.

> **⚠️ Proof of Concept**: This project was built entirely through vibe coding and experimentation. It's not production-ready but demonstrates cool AI-powered face segmentation and voice-responsive animations!

## Features

- 📷 **Webcam Integration**: Capture photos directly from your webcam
- 🎯 **Face Segmentation**: Uses SAM (Segment Anything Model) to precisely crop out your face
- 🎤 **Voice Feedback**: Listens to your microphone and creates visual feedback based on voice amplitude
- ✨ **Real-time Animation**: The segmented face flickers and scales based on your voice
- 🔄 **Easy Reset**: Create new avatars anytime

The code is probably not perfect, but it works and did it's job! That's the beauty of vibe coding - sometimes the best projects come from just following your curiosity.

## Setup Instructions

### 1. Activate Virtual Environment

```bash
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download SAM Model

Download the SAM model checkpoint (~375MB) from the [Segment Anything repository](https://github.com/facebookresearch/segment-anything#model-checkpoints) and place it as `sam_vit_b_01ec64.pth` in the project root.

### 4. Run the Application

```bash
python app.py
```

### 5. Open Your Browser

Navigate to `http://localhost:8086`

## How to Use

1. **Start Camera**: Click "Start Camera" to access your webcam
2. **Capture Photo**: Click "Capture Photo" to take a picture
3. **Create Avatar**: Click "Create Avatar" to process the image and segment your face
4. **Voice Feedback**: Start talking! The avatar will respond to your voice with visual effects
5. **New Photo**: Click "New Photo" to start over with a fresh capture

## Technical Details

- **Backend**: Flask with Python
- **Frontend**: Vanilla HTML, CSS, and JavaScript
- **Face Segmentation**: Meta's Segment Anything Model (SAM)
- **Voice Processing**: Web Audio API for real-time amplitude detection
- **Image Processing**: OpenCV and PIL for image manipulation

## Requirements

- Python 3.8+
- Modern web browser with camera and microphone access
- ~375MB disk space for the SAM model
- Flask and dependencies (see requirements.txt)

## Troubleshooting

- **Camera not working**: Make sure to allow camera permissions in your browser
- **Microphone not working**: Check browser permissions for microphone access
- **SAM model errors**: Ensure the model file is downloaded correctly
- **Performance issues**: The app works best with good lighting and clear face visibility

## Browser Compatibility

- Chrome/Chromium (recommended)
- Firefox
- Safari
- Edge

Note: HTTPS may be required for camera/microphone access in some browsers.

## License

This project is released under the **MIT License** - feel free to use, modify, and distribute as you please!

```
MIT License

Copyright (c) 2024 Face Avatar Creator

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Disclaimer

This is a **proof of concept** built through vibe coding and experimentation. While it demonstrates cool AI capabilities, it's not intended for production use. Use at your own risk and have fun! 🎉
