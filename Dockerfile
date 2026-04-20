# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Copy the current directory contents into the container at /app
COPY . /app

# Install any needed packages specified in requirements.txt
# Using --no-cache-dir to keep the image size small
RUN pip install --no-cache-dir -r requirements.txt

# Make sure Hugging Face Spaces knows which port to bind to
ENV PORT=7860
EXPOSE $PORT

# Define environment variable
ENV MODEL_PATH=/app/unet_final.pth

# Run app.py when the container launches
CMD ["python", "app.py"]
