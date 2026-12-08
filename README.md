# Gesture 3D – Hand-Controlled 3D Drawing System

\<p align="center">   \<strong>Turning Hand Gestures into Digital Creations!\</strong> \</p>

## 👩‍💻 About the Project

Gesture 3D is a hand gesture-controlled 3D drawing and object manipulation system developed using Python, OpenCV, MediaPipe, NumPy, and Pygame.

The application allows users to draw shapes and manipulate 3D-style objects using natural hand gestures through a webcam, without requiring a mouse or keyboard for object interaction.

## 🎯 Objectives

- Develop a touch-free drawing application.
- Detect and recognize hand gestures in real time.
- Convert 2D drawings into 3D-style objects.
- Manipulate objects using hand movements.
- Build an interactive drawing workspace.

## ✨ Features

- Real-time hand tracking.
- Gesture-based drawing.
- Automatic geometric shape recognition.
- 3D-style object creation.
- Object movement and rotation.
- Object scaling.
- Colour customization.
- Object deletion.
- Clear-all workspace functionality.
- Interactive graphical user interface.

## 🖐️ Gesture Controls

| Gesture          | Function        |
| ---------------- | --------------- |
| ☝️ Index Finger  | Draw            |
| ✊ Fist           | Move Object     |
| 🖐️ Open Hand    | Rotate Object   |
| 🖖 Three Fingers | Scale Object    |
| 👍 Thumbs Up     | Change Colour   |
| 👎 Thumbs Down   | Delete Object   |
| 👐 Both Hands    | Clear Workspace |

## 🛠️ Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Pygame
- Visual Studio Code

## 🏗️ System Workflow

1. Webcam captures live video.
2. OpenCV processes the camera frames.
3. MediaPipe detects hand landmarks.
4. Custom Python logic recognizes hand gestures.
5. The application performs the corresponding drawing or object manipulation action.
6. Pygame displays the interactive workspace.

## 📂 Project Structure

```text
Gesture-3D/
│
├── gesture_3d.py
├── object_3d.py
├── main.py
├── three_d_test.py
├── README.md
├── LICENSE
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sviswanathanp123-dot/Gesture-3D.git
```

### 2. Open the project folder

```bash
cd Gesture-3D
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install mediapipe==0.10.21
python -m pip install opencv-contrib-python==4.11.0.86
python -m pip install numpy pygame
```

### 6. Run the application

```bash
python gesture_3d.py
```

## 💻 Requirements

- Python 3.12
- Webcam
- Windows operating system (tested development setup)
- Visual Studio Code
- Required Python libraries

## 🚀 Future Enhancements

- Improved gesture recognition accuracy.
- Advanced 3D modelling capabilities.
- Additional geometric shapes.
- Save and load drawing projects.
- Export objects to standard 3D file formats.
- Enhanced user interface.

## 👩‍💻 Developer

**Name:** Swathilakshmi V

**GitHub:** [@sviswanathanp123-dot](https://github.com/sviswanathanp123-dot)

**Project:** Gesture 3D – Hand-Controlled 3D Drawing System

**Domain:** Computer Vision / Artificial Intelligence

## 📜 License

This project is licensed under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

---

\<p align="center">
&#x20; \<strong>Gesture 3D – Turning Hand Gestures into Digital Creations!\</strong>
\</p>
