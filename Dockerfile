FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create results directory
RUN mkdir -p results

# Expose port (Cloud Run sets PORT env var)
EXPOSE 8080

# Run the dashboard server
CMD ["python", "api/server.py"]