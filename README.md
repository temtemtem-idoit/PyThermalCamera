TC002C Duo Thermal Viewer
A Python program for the Topdon TC002C Duo thermal camera. It shows a live picture with temperatures in °C.

Features

Live view with the hottest, coldest and centre temperatures, plus readings under the mouse, pinned spots and measuring boxes
Several colour palettes (Inferno, Jet, Turbo, and more), or your own colours
A temperature range that follows the scene automatically, or that you lock and set by hand
Calibration against reference temperatures, for more accurate readings
Photos saved as PNG, with the temperature data as CSV and NPY
Video recording
Works on Windows, macOS and Linux. A demo mode lets you try it without a camera.
Use it in your own projects
All the camera handling is in thermal_core.py, one file that needs only numpy and OpenCV. Copy it into your project to read temperatures, make coloured pictures, take photos or record videos in a few lines:


from thermal_core import capture_photo
capture_photo("photos", colormap="jet", temp_range=(20, 40))#

*make sure camera 0 is the thermal camera
*if errors persist deinstall (if installed) Topview application and drivers from windows
