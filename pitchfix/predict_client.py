import asyncio
import json
import uuid
import websockets
import time
import datetime

def convert_time_points(input_dict):  
    print(input_dict)
    result = []  
    for item in input_dict.values():  
        words = item["words"]  
        for i, word in enumerate(words):  
            wav_s = item["cli_s_points"][i] / 100.0  
            wav_e = item["cli_e_points"][i] / 100.0  
            ref_s = item["org_s_points"][i] / 100.0  
            ref_e = item["org_e_points"][i] / 100.0  
            result.append((wav_s, ref_s))  
    return result  

class main_client():
    def __init__(self):
        # s = socket(AF_INET, SOCK_DGRAM)
        # s.connect(('8.8.8.8', 80))
        # self.ip = s.getsockname()[0]
        self.ip = "172.16.5.99"
        self.port = 7092
        id = uuid.uuid4()

    async def run(self, arg):
        print("ws://{}:{}/websocket?id=1123&stageId=495976085512392704".format(self.ip, self.port))
        async with websockets.connect(
                "ws://{}:{}/websocket?id=1123&stageId=495976085512392704".format(self.ip, self.port),
                ping_interval=None) as websocket:
            await websocket.send(json.dumps(arg))
            a = await websocket.recv()
            return convert_time_points(json.loads(a))

    async def send_message(self):
        job_name = str(uuid.uuid4())
        i = 0
        async with websockets.connect(
                "ws://{}:{}/websocket?id=1123&stageId=495976085512392704".format(self.ip, self.port),
                ping_interval=None) as websocket:
            while True:
                time.sleep(0.5)
                await websocket.send("hello {} {}".format(job_name, i))
                i = i + 1

    async def recv_message(self):
        async with websockets.connect(
                "ws://{}:{}/websocket?id=1123&stageId=495976085512392704".format(self.ip, self.port),
                ping_interval=None) as websocket:
            while True:
                a = await websocket.recv()
                print(a)

    async def send_and_recv_message(self):
        job_name = str(uuid.uuid4())
        i = 0
        async with websockets.connect(
                "ws://{}:{}".format(self.ip, self.port),
                ping_interval=None) as websocket:
            while True:
                time.sleep(0.5)
                await websocket.send("hello {} {}".format(job_name, i))
                i = i + 1
                a = await websocket.recv()
                print(a)

    async def auth_test(self):
        print("to connect")
        async with websockets.connect("ws://{}:{}/websockets".format(self.ip, 7092),
                                      ping_interval=None) as websocket:
            print("connected")
            arg = {
                "func": ["master_and_mixer", "auth_test"],
                "args": {"args": {}}
            }
            await websocket.send(json.dumps(arg))
            a = await websocket.recv()
            print(a)
        return a


if __name__ == '__main__':
    self = main_client()
    self.ip = "192.168.111.15"
    self.port = 6093
    arg = {
        "func": ["Lyric_timstamp_analysis", "get_user_lyric_timestamp"],
        "args": {

                "cli_record_path": "/data/code/PythonProjects/DiffPitcher/outputs/52首diffpitch修音高歌曲音频/679632如愿642分/679632如愿642分-用户演唱干声.m4a",
                "music_id": 679632,

        }
    }
    result = asyncio.run(self.run(arg))
    for v in result:
        print(v)
