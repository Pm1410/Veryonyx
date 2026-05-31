import asyncio
import websockets

async def test_ws():
    async with websockets.connect('ws://127.0.0.1:8000/ws') as websocket:
        print("Connected")
        message = await websocket.recv()
        print(f"Received: {message[:100]}")

asyncio.run(test_ws())
