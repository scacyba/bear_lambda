FROM public.ecr.aws/lambda/python:3.12

# Install system libraries required by OpenCV
RUN dnf install -y \
      mesa-libGL \
      libXext \
      libSM \
      libXrender \
      glib2 \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# Install Python dependencies first for better layer caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model assets
COPY lambda_function.py ./
COPY model ./model

# Lambda handler
CMD ["lambda_function.lambda_handler"]
