import asyncio
import json
import uuid
import websockets
import time
import datetime


class main_client():
    def __init__(self):
        # s = socket(AF_INET, SOCK_DGRAM)
        # s.connect(('8.8.8.8', 80))
        # self.ip = s.getsockname()[0]
        self.ip = "172.16.5.99"
        self.port = 7092
        id = uuid.uuid4()

    async def test_python(self, arg):
        print("ws://{}:{}/websocket?id=1123&stageId=495976085512392704".format(self.ip, self.port))
        async with websockets.connect(
                "ws://{}:{}/websocket?id=1123&stageId=495976085512392704".format(self.ip, self.port),
                ping_interval=None) as websocket:
            await websocket.send(json.dumps(arg))
            print(datetime.datetime.now(), arg)
            a = await websocket.recv()
            print(datetime.datetime.now(), a)
            a = await websocket.recv()
            print(datetime.datetime.now(), a)
            return json.loads(a)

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

    async def 修音图像测试(self, arg):
        results = []
        async with websockets.connect("ws://{}:{}/websockets".format(self.ip, self.port),
                                      ping_interval=None) as websocket:
            await websocket.send(json.dumps(arg))
            a = await websocket.recv()
            print(a)
            a = await websocket.recv()
            print(a)
            results.append(json.loads(a))
        return results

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

    @staticmethod
    def 获取网络音频头信息(url, mp3_head_bytes=10000, m4a_bytes=5000000):
        if url.startswith("http"):
            import requests
            from io import BytesIO
            import base64
            import json
            from mutagen.mp3 import MP3
            from mutagen.id3 import ID3, TXXX
            from mutagen.mp4 import MP4, MP4Cover
            """
            根据文件类型采用不同策略读取元数据
            """
            head = requests.head(url, timeout=8)
            if "Content-Length" not in head.headers:
                return {"success": False, "error": "无法获取 Content-Length"}
            total_size = int(head.headers["Content-Length"])
            # 根据文件扩展名判断类型
            is_m4a = url.lower().endswith(".m4a") or url.lower().endswith(".mp4")
            if is_m4a:
                start = max(0, total_size - m4a_bytes)
                headers = {"Range": f"bytes={start}-{total_size - 1}"}
                # headers = {"Range": f"bytes=0-{m4a_bytes-1}"}
                resp = requests.get(url, headers=headers, timeout=8)
                if resp.status_code not in [200, 206]:
                    return {"success": False, "error": "M4A尾部 Range 请求失败"}
                bio = BytesIO(resp.content)
                result = {
                    "success": True,
                    "format": "m4a",
                    "file_size": total_size,
                    "http_status": resp.status_code,
                }
                try:
                    audio = MP4(bio)
                    # MP4/M4A 标签
                    tags = audio.tags if audio.tags else {}
                    print(tags)
                    # 专门解析 ©cmt comment
                    if "©cmt" in tags:
                        try:
                            raw = tags["©cmt"][0]
                            try:
                                result["comment_json"] = json.loads(raw)
                            except:
                                decoded = base64.b64decode(raw).decode()
                                result["comment_json"] = json.loads(decoded)
                        except Exception as e:
                            result["comment_error"] = str(e)
                    return result
                except Exception as e:
                    result["parse_error"] = str(e)
                    return result
            else:
                headers = {"Range": f"bytes=0-{mp3_head_bytes - 1}"}
                resp = requests.get(url, headers=headers, timeout=15)
                if resp.status_code not in [200, 206]:
                    return {"success": False, "error": "MP3头部 Range 请求失败"}
                bio = BytesIO(resp.content)
                result = {
                    "success": True,
                    "format": "mp3",
                    "file_size": total_size,
                    "http_status": resp.status_code,
                }
                try:
                    bio.seek(0)
                    tags = ID3(bio)
                    for key in tags.keys():
                        frame = tags.get(key)
                        if isinstance(frame, TXXX):
                            result[key] = frame.text
                        else:
                            try:
                                result[key] = frame.text
                            except:
                                result[key] = str(frame)
                    if "TXXX:comment" in result:
                        try:
                            raw = result["TXXX:comment"][0]
                            decoded = base64.b64decode(raw).decode()
                            result["comment_json"] = json.loads(decoded)
                        except Exception as e:
                            result["comment_error"] = str(e)
                except Exception as e:
                    result["id3_error"] = str(e)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return result
        else:
            import json
            from mutagen.id3 import ID3, TIT2, TALB, TPE1, TPE2, TRCK, TYER, TCON, COMM, APIC
            from mutagen.mp3 import MP3
            from mutagen.flac import FLAC, Picture
            from mutagen.mp4 import MP4, MP4Cover
            import base64
            from mutagen import File
            class FileMetaData:
                @staticmethod
                def add_mp3_metadata(file_path, metadata):
                    """
                    为MP3文件添加ID3标签
                    metadata: 字典，包含以下键值对（可选）
                    """
                    audio = MP3(file_path)

                    # 如果文件没有ID3标签，添加一个
                    if audio.tags is None:
                        audio.add_tags()

                    # 添加文本标签
                    if 'title' in metadata:
                        audio.tags.add(TIT2(encoding=3, text=metadata['title']))
                    if 'artist' in metadata:
                        audio.tags.add(TPE1(encoding=3, text=metadata['artist']))
                    if 'album' in metadata:
                        audio.tags.add(TALB(encoding=3, text=metadata['album']))
                    if 'album_artist' in metadata:
                        audio.tags.add(TPE2(encoding=3, text=metadata['album_artist']))
                    if 'track_number' in metadata:
                        audio.tags.add(TRCK(encoding=3, text=str(metadata['track_number'])))
                    if 'year' in metadata:
                        audio.tags.add(TYER(encoding=3, text=str(metadata['year'])))
                    if 'genre' in metadata:
                        audio.tags.add(TCON(encoding=3, text=metadata['genre']))
                    if 'comment' in metadata:
                        audio.tags.add(COMM(encoding=3, lang='eng', desc='desc', text=metadata['comment']))
                    # 添加专辑封面
                    if 'cover_path' in metadata:
                        with open(metadata['cover_path'], 'rb') as img:
                            audio.tags.add(APIC(
                                encoding=3,  # UTF-8
                                mime='image/jpeg',  # 或 'image/png'
                                type=3,  # 3表示封面图片
                                desc='Cover',
                                data=img.read()
                            ))
                    audio.save()

                @staticmethod
                def add_flac_metadata(file_path, metadata):
                    """为FLAC文件添加元数据"""
                    audio = FLAC(file_path)

                    # 添加文本元数据
                    if 'title' in metadata:
                        audio['title'] = metadata['title']
                    if 'artist' in metadata:
                        audio['artist'] = metadata['artist']
                    if 'album' in metadata:
                        audio['album'] = metadata['album']
                    if 'albumartist' in metadata:
                        audio['albumartist'] = metadata['albumartist']
                    if 'tracknumber' in metadata:
                        audio['tracknumber'] = str(metadata['tracknumber'])
                    if 'date' in metadata:
                        audio['date'] = str(metadata['date'])
                    if 'genre' in metadata:
                        audio['genre'] = metadata['genre']
                    if 'comment' in metadata:
                        audio['comment'] = metadata['comment']

                    # 添加专辑封面
                    if 'cover_path' in metadata:
                        image = Picture()
                        with open(metadata['cover_path'], 'rb') as f:
                            image.data = f.read()
                        image.type = 3  # 封面图片
                        image.mime = 'image/jpeg'
                        image.desc = 'Front Cover'
                        audio.add_picture(image)

                    audio.save()

                @staticmethod
                def add_mp4_metadata(file_path, metadata):
                    """为MP4/M4A文件添加元数据"""
                    audio = MP4(file_path)
                    tags = {
                        'title': '\xa9nam',
                        'artist': '\xa9ART',
                        'album': '\xa9alb',
                        'album_artist': 'aART',
                        'track_number': 'trkn',
                        'year': '\xa9day',
                        'genre': '\xa9gen',
                        'comment': '\xa9cmt',
                        'composer': '\xa9wrt',
                        'lyrics': '\xa9lyr',
                        'copyright': 'cprt',
                        'tempo': 'tmpo'
                    }
                    for key, value in metadata.items():
                        if key in tags:
                            if key == 'track_number':
                                # 轨道号需要特殊处理
                                audio[tags[key]] = [(metadata['track_number'], 0)]
                            elif key == 'tempo':
                                # 节奏/BPM
                                audio[tags[key]] = [int(value)]
                            else:
                                audio[tags[key]] = [str(value)]
                    if 'cover_path' in metadata:
                        with open(metadata['cover_path'], 'rb') as f:
                            cover_data = f.read()
                        # 根据图片类型设置格式
                        if metadata['cover_path'].lower().endswith('.png'):
                            audio["covr"] = [MP4Cover(cover_data, imageformat=MP4Cover.FORMAT_PNG)]
                        else:
                            audio["covr"] = [MP4Cover(cover_data, imageformat=MP4Cover.FORMAT_JPEG)]
                    audio.save()

                @staticmethod
                def read_metadata(file_path):
                    """读取音频文件元数据"""
                    meta_data = {}
                    audio = File(file_path)
                    for key, value in audio.tags.items():
                        meta_data[key] = value
                    meta_data['duration'] = audio.info.length
                    meta_data['bitrate'] = audio.info.bitrate
                    return meta_data

            result = FileMetaData().read_metadata(url)
            if 'mp3' in url:
                b = json.loads(base64.b64decode(result['TXXX:comment'][0]).decode())
            if 'm4a' in url or 'mp4' in url:
                b = json.loads(base64.b64decode(result['©cmt'][0]).decode())
            print(json.dumps(b, ensure_ascii=False, indent=2))
            return b


if __name__ == '__main__':
    self = main_client()
    self.ip = "172.16.5.99"
    arg = {
        "func": ["master_and_mixer", "run_ADR_new"],
        "args": {
            "args": {
                "target_path": "#",
                "url": "http://v.meiktv.com/userRecordVoiceDry/audio/20251211/10291/978979960161861632/460281_251211061537006635.m4a",
                "output_dir": "/mnt/d/record_ex/985963354514837504/458017804/31582489/",
                "music_id": "460281",
                "EQ_reverb": False,
                "echo_revrerb": False,
                "beat_align": True,
                "acc": False,
            },
            "task_id": "{BD8E0378-48AF-453F-81E1-B48141717801}",
            "tune_task_id": 31582489}
    }
    result = asyncio.run(self.test_python(arg))
    result_url = "http://172.16.5.99:8790/file/{}".format(result["downlodpath"])

    # self.获取网络音频头信息(
    #     "http://v.meiktv.com/audio/202601/11/1026/990272717555793920/20/1/audio_e0fd700149c0eb8645c988066bd1c986.mp3")
    # asyncio.run(self.auth_test())
    # arg = {
    #     "func": ["master_and_mixer", "agile_testing"],
    #     "args": {
    #         "args": {
    #             "name": 'develop_demo_test',
    #             "music_id": 464315,
    #             "track_1_args": {
    #                 "record_url": "https://v.meiktv.com/audio/20250823/10429/939126499186606080/452389_250823085653009181.m4a",
    #                 "echo_revrerb": True,
    #                 "EQ_reverb": True,
    #                 "beat_align": True
    #             },
    #             "stream2_args": {
    #             }
    #         }
    #     }
    # }
    # asyncio.run(self.修音图像测试(arg))
    # a = asyncio.run(self.批量修音测试(configs))
    # result = pd.DataFrame(a)
    # result.to_excel("result.xlsx")
