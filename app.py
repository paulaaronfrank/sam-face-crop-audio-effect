from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import base64
import io
from PIL import Image
import numpy as np
import cv2
import torch
from segment_anything import sam_model_registry, SamPredictor
import tempfile
import json
import time
from datetime import datetime

app = Flask(__name__)

# Global variables for SAM model
sam_model = None
sam_predictor = None

def save_step_image(image, step_name, session_id):
    """Save an image at a specific processing step"""
    try:
        # Create image_steps directory if it doesn't exist
        steps_dir = "image_steps"
        if not os.path.exists(steps_dir):
            os.makedirs(steps_dir)
        
        # Create session directory
        session_dir = os.path.join(steps_dir, session_id)
        if not os.path.exists(session_dir):
            os.makedirs(session_dir)
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%H%M%S_%f")[:-3]  # Include milliseconds
        filename = f"{timestamp}_{step_name}.png"
        filepath = os.path.join(session_dir, filename)
        
        # Save the image
        cv2.imwrite(filepath, image)
        print(f"💾 Saved step image: {filepath}")
        return filepath
    except Exception as e:
        print(f"❌ Error saving step image: {e}")
        return None

def load_sam_model():
    """Load the SAM model for face segmentation"""
    global sam_model, sam_predictor
    
    # Check if model is already loaded
    if sam_model is not None:
        print("SAM model already loaded")
        return
    
    try:
        # Download and load SAM model (using the smallest model for faster loading)
        sam_checkpoint = "sam_vit_b_01ec64.pth"
        model_type = "vit_b"
        
        # If model file doesn't exist, we'll use a placeholder for now
        if not os.path.exists(sam_checkpoint):
            print(f"SAM model not found at {sam_checkpoint}. Please download sam_vit_b_01ec64.pth")
            return
        
        print(f"Loading SAM model from {sam_checkpoint}...")
        print(f"Model type: {model_type}")
        
        # Set device (use CPU if CUDA not available)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        sam_model = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        sam_model.to(device=device)
        sam_predictor = SamPredictor(sam_model)
        print("✅ SAM model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading SAM model: {e}")
        import traceback
        traceback.print_exc()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/capture', methods=['POST'])
def capture_photo():
    """Handle photo capture and face segmentation"""
    try:
        data = request.get_json()
        image_data = data['image']
        
        # Generate session ID for this processing session
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"🔄 Starting photo processing session: {session_id}")
        
        # Remove data URL prefix
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to OpenCV format
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Save original image
        save_step_image(cv_image, "01_original", session_id)
        
        # Load SAM model if not already loaded
        load_sam_model()
        
        if sam_predictor is not None:
            print("✅ Using SAM for face segmentation")
            # First, use OpenCV to detect faces for better SAM input points
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            print(f"OpenCV detected {len(faces)} faces")
            
            # Save grayscale image
            save_step_image(gray, "02_grayscale", session_id)
            
            if len(faces) > 0:
                # Get the largest face
                face = max(faces, key=lambda x: x[2] * x[3])
                x, y, w, h = face
                
                # Draw face rectangle on image and save
                face_rect_image = cv_image.copy()
                cv2.rectangle(face_rect_image, (x, y), (x + w, y + h), (0, 255, 0), 3)
                save_step_image(face_rect_image, "03_face_detected", session_id)
                
                # Use SAM for precise face segmentation
                print("Setting image for SAM...")
                sam_predictor.set_image(cv_image)
                
                # Create input points focused on the upper face area only (avoid neck/chest)
                face_center_x = x + w // 2
                face_center_y = y + h // 3  # Move up to focus on face, not neck
                
                # Create input points focused on face features only
                input_points = np.array([
                    [face_center_x, face_center_y],           # Center of upper face
                    [x + w//4, y + h//6],                    # Top-left (forehead area)
                    [x + 3*w//4, y + h//6],                  # Top-right (forehead area)
                    [x + w//4, y + h//3],                    # Mid-left (eye area)
                    [x + 3*w//4, y + h//3],                  # Mid-right (eye area)
                    [x + w//2, y + h//2],                    # Nose area
                    [x + w//3, y + 2*h//3],                  # Left cheek
                    [x + 2*w//3, y + 2*h//3]                 # Right cheek
                ])
                input_labels = np.array([1, 1, 1, 1, 1, 1, 1, 1])  # All foreground points
                
                # Draw input points on image and save
                points_image = cv_image.copy()
                for i, point in enumerate(input_points):
                    color = (0, 0, 255) if i == 0 else (255, 0, 0)  # Red for center, blue for others
                    cv2.circle(points_image, tuple(point.astype(int)), 8, color, -1)
                    cv2.putText(points_image, str(i), (point[0]+10, point[1]-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                save_step_image(points_image, "04_sam_input_points", session_id)
                
                print(f"Input points: {input_points}")
                print("Running SAM prediction...")
                
                # Predict mask with multiple points
                masks, scores, logits = sam_predictor.predict(
                    point_coords=input_points,
                    point_labels=input_labels,
                    multimask_output=True,
                )
                
                print(f"SAM returned {len(masks)} masks with scores: {scores}")
                
                # Save all masks
                for i, mask in enumerate(masks):
                    mask_vis = (mask * 255).astype(np.uint8)
                    save_step_image(mask_vis, f"05_sam_mask_{i}_score_{scores[i]:.3f}", session_id)
                
                # Use the best mask
                best_mask = masks[np.argmax(scores)]
                print(f"Best mask shape: {best_mask.shape}, unique values: {np.unique(best_mask)}")
                
                # Save the best mask
                best_mask_vis = (best_mask * 255).astype(np.uint8)
                save_step_image(best_mask_vis, "06_best_mask", session_id)
                
                # Apply mask to create face-only image with smooth edges
                face_image = cv_image.copy()
                
                # Create a smooth mask by applying Gaussian blur
                smooth_mask = cv2.GaussianBlur(best_mask.astype(np.uint8) * 255, (21, 21), 0)
                smooth_mask = smooth_mask.astype(np.float32) / 255.0
                
                # Save smooth mask
                smooth_mask_vis = (smooth_mask * 255).astype(np.uint8)
                save_step_image(smooth_mask_vis, "07_smooth_mask", session_id)
                
                # Apply the smooth mask
                for c in range(3):
                    face_image[:, :, c] = face_image[:, :, c] * smooth_mask
                
                # Save face with mask applied
                save_step_image(face_image, "08_face_with_mask", session_id)
                
                # Create a more precise face crop by finding the bounding box of the mask
                mask_binary = (smooth_mask > 0.1).astype(np.uint8)
                contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if contours:
                    # Get the largest contour (the face)
                    largest_contour = max(contours, key=cv2.contourArea)
                    x_mask, y_mask, w_mask, h_mask = cv2.boundingRect(largest_contour)
                    
                    # Crop the face area with some padding
                    padding = 20
                    x_crop = max(0, x_mask - padding)
                    y_crop = max(0, y_mask - padding)
                    w_crop = min(cv_image.shape[1] - x_crop, w_mask + 2 * padding)
                    h_crop = min(cv_image.shape[0] - y_crop, h_mask + 2 * padding)
                    
                    # Crop the face
                    face_crop = face_image[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    face_mask_crop = smooth_mask[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    
                    # Save cropped face
                    save_step_image(face_crop, "09_face_cropped", session_id)
                    
                    # Create 100x200 panel with translucent background
                    panel_width, panel_height = 100, 200
                    panel = np.zeros((panel_height, panel_width, 4), dtype=np.uint8)  # RGBA
                    
                    # Resize face to fit panel while maintaining aspect ratio
                    face_h, face_w = face_crop.shape[:2]
                    aspect_ratio = face_w / face_h
                    
                    if aspect_ratio > panel_width / panel_height:
                        # Face is wider, fit to width
                        new_width = panel_width - 20  # 10px padding on each side
                        new_height = int(new_width / aspect_ratio)
                    else:
                        # Face is taller, fit to height
                        new_height = panel_height - 20  # 10px padding on each side
                        new_width = int(new_height * aspect_ratio)
                    
                    # Resize face
                    face_resized = cv2.resize(face_crop, (new_width, new_height))
                    face_mask_resized = cv2.resize(face_mask_crop, (new_width, new_height))
                    
                    # Center the face on the panel
                    start_x = (panel_width - new_width) // 2
                    start_y = (panel_height - new_height) // 2
                    
                    # Create RGBA version of the face
                    face_rgba = np.zeros((new_height, new_width, 4), dtype=np.uint8)
                    face_rgba[:, :, :3] = face_resized
                    face_rgba[:, :, 3] = (face_mask_resized * 255).astype(np.uint8)  # Alpha channel
                    
                    # Place face on panel
                    panel[start_y:start_y+new_height, start_x:start_x+new_width] = face_rgba
                    
                    # Save the panel
                    save_step_image(panel, "10_face_panel_100x200", session_id)
                    
                    # Create black silhouette version for voice feedback
                    black_silhouette = np.zeros((panel_height, panel_width, 4), dtype=np.uint8)  # RGBA
                    # Use the same positioning as the face
                    black_face = np.zeros((new_height, new_width, 3), dtype=np.uint8)
                    # Apply the same mask to create black silhouette with proper shape
                    black_face_rgba = np.zeros((new_height, new_width, 4), dtype=np.uint8)
                    black_face_rgba[:, :, :3] = black_face  # Black color
                    black_face_rgba[:, :, 3] = (face_mask_resized * 255).astype(np.uint8)  # Alpha from mask
                    
                    # Place the black silhouette on the panel with proper alpha blending
                    for c in range(3):
                        black_silhouette[start_y:start_y+new_height, start_x:start_x+new_width, c] = black_face_rgba[:, :, c]
                    black_silhouette[start_y:start_y+new_height, start_x:start_x+new_width, 3] = black_face_rgba[:, :, 3]
                    
                    # Save black silhouette
                    save_step_image(black_silhouette, "11_black_silhouette_100x200", session_id)
                    
                    # For web display, keep the RGBA panel (with transparency)
                    # Convert to base64 with alpha channel preserved
                    face_image = panel
                    
                else:
                    # Fallback if no contours found
                    face_image = cv2.addWeighted(face_image, 1.2, face_image, 0, 10)
                
                # Save final result
                save_step_image(face_image, "11_final_result", session_id)
                
            else:
                # No face detected, use center point as fallback
                print("⚠️ No face detected by OpenCV, using center point fallback")
                sam_predictor.set_image(cv_image)
                height, width = cv_image.shape[:2]
                center_x, center_y = width // 2, height // 2
                
                # Draw center point and save
                center_image = cv_image.copy()
                cv2.circle(center_image, (center_x, center_y), 10, (0, 0, 255), -1)
                cv2.putText(center_image, "Center Point", (center_x+15, center_y-15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                save_step_image(center_image, "04_no_face_center_point", session_id)
                
                input_point = np.array([[center_x, center_y]])
                input_label = np.array([1])
                
                masks, scores, logits = sam_predictor.predict(
                    point_coords=input_point,
                    point_labels=input_label,
                    multimask_output=True,
                )
                
                # Save fallback masks
                for i, mask in enumerate(masks):
                    mask_vis = (mask * 255).astype(np.uint8)
                    save_step_image(mask_vis, f"05_fallback_mask_{i}_score_{scores[i]:.3f}", session_id)
                
                best_mask = masks[np.argmax(scores)]
                face_image = cv_image.copy()
                face_image[~best_mask] = [0, 0, 0]
                save_step_image(face_image, "06_fallback_result", session_id)
            
            # Convert back to base64 (handle both BGR and RGBA)
            if len(face_image.shape) == 3 and face_image.shape[2] == 4:
                # RGBA image - encode as PNG to preserve alpha
                _, buffer = cv2.imencode('.png', face_image)
            else:
                # BGR image - encode as PNG
                _, buffer = cv2.imencode('.png', face_image)
            face_image_b64 = base64.b64encode(buffer).decode('utf-8')
            
            # Also encode black silhouette if available
            black_silhouette_b64 = None
            if 'black_silhouette' in locals():
                # Handle RGBA black silhouette
                if len(black_silhouette.shape) == 3 and black_silhouette.shape[2] == 4:
                    _, black_buffer = cv2.imencode('.png', black_silhouette)
                else:
                    _, black_buffer = cv2.imencode('.png', black_silhouette)
                black_silhouette_b64 = base64.b64encode(black_buffer).decode('utf-8')
            
            response_data = {
                'success': True,
                'face_image': f'data:image/png;base64,{face_image_b64}',
                'faces_detected': len(faces) if 'faces' in locals() else 0
            }
            
            if black_silhouette_b64:
                response_data['black_silhouette'] = f'data:image/png;base64,{black_silhouette_b64}'
            
            return jsonify(response_data)
        else:
            # Fallback: use OpenCV face detection only
            print("⚠️ SAM not available, using OpenCV-only face detection")
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            print(f"OpenCV detected {len(faces)} faces")
            
            # Save grayscale for OpenCV fallback
            save_step_image(gray, "02_opencv_grayscale", session_id)
            
            if len(faces) > 0:
                face = max(faces, key=lambda x: x[2] * x[3])
                x, y, w, h = face
                
                # Draw face rectangle
                face_rect_image = cv_image.copy()
                cv2.rectangle(face_rect_image, (x, y), (x + w, y + h), (0, 255, 0), 3)
                save_step_image(face_rect_image, "03_opencv_face_detected", session_id)
                
                # Create a smooth mask
                mask = np.zeros(gray.shape, dtype=np.uint8)
                cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
                mask = cv2.GaussianBlur(mask, (21, 21), 0)
                mask = mask.astype(np.float32) / 255.0
                
                # Save mask
                mask_vis = (mask * 255).astype(np.uint8)
                save_step_image(mask_vis, "04_opencv_mask", session_id)
                
                face_image = cv_image.copy()
                for c in range(3):
                    face_image[:, :, c] = face_image[:, :, c] * mask
                
                # Save face with mask applied
                save_step_image(face_image, "05_opencv_face_with_mask", session_id)
                
                # Create precise face crop for OpenCV fallback
                mask_binary = (mask > 0.1).astype(np.uint8)
                contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if contours:
                    # Get the largest contour (the face)
                    largest_contour = max(contours, key=cv2.contourArea)
                    x_mask, y_mask, w_mask, h_mask = cv2.boundingRect(largest_contour)
                    
                    # Crop the face area with some padding
                    padding = 20
                    x_crop = max(0, x_mask - padding)
                    y_crop = max(0, y_mask - padding)
                    w_crop = min(cv_image.shape[1] - x_crop, w_mask + 2 * padding)
                    h_crop = min(cv_image.shape[0] - y_crop, h_mask + 2 * padding)
                    
                    # Crop the face
                    face_crop = face_image[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    face_mask_crop = mask[y_crop:y_crop+h_crop, x_crop:x_crop+w_crop]
                    
                    # Save cropped face
                    save_step_image(face_crop, "06_opencv_face_cropped", session_id)
                    
                    # Create 100x200 panel with translucent background
                    panel_width, panel_height = 100, 200
                    panel = np.zeros((panel_height, panel_width, 4), dtype=np.uint8)  # RGBA
                    
                    # Resize face to fit panel while maintaining aspect ratio
                    face_h, face_w = face_crop.shape[:2]
                    aspect_ratio = face_w / face_h
                    
                    if aspect_ratio > panel_width / panel_height:
                        # Face is wider, fit to width
                        new_width = panel_width - 20  # 10px padding on each side
                        new_height = int(new_width / aspect_ratio)
                    else:
                        # Face is taller, fit to height
                        new_height = panel_height - 20  # 10px padding on each side
                        new_width = int(new_height * aspect_ratio)
                    
                    # Resize face
                    face_resized = cv2.resize(face_crop, (new_width, new_height))
                    face_mask_resized = cv2.resize(face_mask_crop, (new_width, new_height))
                    
                    # Center the face on the panel
                    start_x = (panel_width - new_width) // 2
                    start_y = (panel_height - new_height) // 2
                    
                    # Create RGBA version of the face
                    face_rgba = np.zeros((new_height, new_width, 4), dtype=np.uint8)
                    face_rgba[:, :, :3] = face_resized
                    face_rgba[:, :, 3] = (face_mask_resized * 255).astype(np.uint8)  # Alpha channel
                    
                    # Place face on panel
                    panel[start_y:start_y+new_height, start_x:start_x+new_width] = face_rgba
                    
                    # Save the panel
                    save_step_image(panel, "07_opencv_face_panel_100x200", session_id)
                    
                    # Create black silhouette version for voice feedback
                    black_silhouette = np.zeros((panel_height, panel_width, 4), dtype=np.uint8)  # RGBA
                    # Use the same positioning as the face
                    black_face = np.zeros((new_height, new_width, 3), dtype=np.uint8)
                    # Apply the same mask to create black silhouette with proper shape
                    black_face_rgba = np.zeros((new_height, new_width, 4), dtype=np.uint8)
                    black_face_rgba[:, :, :3] = black_face  # Black color
                    black_face_rgba[:, :, 3] = (face_mask_resized * 255).astype(np.uint8)  # Alpha from mask
                    
                    # Place the black silhouette on the panel with proper alpha blending
                    for c in range(3):
                        black_silhouette[start_y:start_y+new_height, start_x:start_x+new_width, c] = black_face_rgba[:, :, c]
                    black_silhouette[start_y:start_y+new_height, start_x:start_x+new_width, 3] = black_face_rgba[:, :, 3]
                    
                    # Save black silhouette
                    save_step_image(black_silhouette, "08_opencv_black_silhouette_100x200", session_id)
                    
                    # For web display, keep the RGBA panel (with transparency)
                    face_image = panel
                
                # Save final OpenCV result
                save_step_image(face_image, "08_opencv_final_result", session_id)
            else:
                face_image = cv_image.copy()
                cv2.putText(face_image, "No face detected", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                save_step_image(face_image, "03_no_face_detected", session_id)
            
            # Handle both BGR and RGBA for OpenCV fallback
            if len(face_image.shape) == 3 and face_image.shape[2] == 4:
                _, buffer = cv2.imencode('.png', face_image)
            else:
                _, buffer = cv2.imencode('.png', face_image)
            face_image_b64 = base64.b64encode(buffer).decode('utf-8')
            
            # Also encode black silhouette if available
            black_silhouette_b64 = None
            if 'black_silhouette' in locals():
                # Handle RGBA black silhouette
                if len(black_silhouette.shape) == 3 and black_silhouette.shape[2] == 4:
                    _, black_buffer = cv2.imencode('.png', black_silhouette)
                else:
                    _, black_buffer = cv2.imencode('.png', black_silhouette)
                black_silhouette_b64 = base64.b64encode(black_buffer).decode('utf-8')
            
            response_data = {
                'success': True,
                'face_image': f'data:image/png;base64,{face_image_b64}',
                'faces_detected': len(faces)
            }
            
            if black_silhouette_b64:
                response_data['black_silhouette'] = f'data:image/png;base64,{black_silhouette_b64}'
            
            return jsonify(response_data)
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

if __name__ == '__main__':
    # Load SAM model on startup
    load_sam_model()
    app.run(debug=True, host='0.0.0.0', port=8086)
