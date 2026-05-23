FROM python:3.11-slim

WORKDIR /app

# Copy everything from deployment_files into the container
COPY . /app

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose the Flask port
EXPOSE 5000

# Start the API
CMD ["python", "app.py"]