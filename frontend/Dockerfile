# Use an official Node.js runtime as the base image
FROM node:18-alpine

# Set environment variables
ENV NODE_ENV=production
ENV PORT=8080
ENV NEXT_TELEMETRY_DISABLED=1

# Create and set the working directory
WORKDIR /app

# Copy package files first for better caching
COPY package*.json ./

# Install all dependencies (including dev dependencies needed for build)
RUN npm install

RUN export NEXT_PUBLIC_API_URL="https://code-translation-api-283805296028.us-central1.run.app/api/v1"

# Copy the rest of the application code
COPY . .

# Build the Next.js application
RUN npm run build

# Remove dev dependencies to reduce image size
RUN npm prune --production

# Expose port for Cloud Run
EXPOSE 8080

# Start the Next.js production server
CMD ["npm", "start"]
