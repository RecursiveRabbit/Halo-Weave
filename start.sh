#!/bin/bash

# Startup script for Attention Heatmap Visualizer

echo "Starting Attention Heatmap Visualizer..."
echo ""

# Check if virtual environment exists
if [ ! -d "backend/venv" ]; then
    echo "Virtual environment not found. Creating..."
    cd backend
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    cd ..
    echo "Virtual environment created and dependencies installed."
    echo ""
fi

# Start backend with supervisor (auto-restarts on model changes)
echo "Starting backend server with auto-restart..."
cd backend
./run_supervised.sh &
BACKEND_PID=$!
cd ..

# Wait for backend to start
sleep 3

# Start frontend server
echo "Starting frontend server..."
cd frontend
python3 -m http.server 8080 &
FRONTEND_PID=$!
cd ..

echo ""
echo "================================================"
echo "Attention Heatmap Visualizer is running!"
echo "================================================"
echo ""
echo "Backend:  http://localhost:8000"
echo "Frontend: http://localhost:8080/public/index.html"
echo "API Docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop both servers"
echo ""

# Wait for Ctrl+C
trap "echo 'Stopping servers...'; kill $BACKEND_PID $FRONTEND_PID; exit" INT
wait
