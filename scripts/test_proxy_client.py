import base64
import requests


def file_to_base64(path):

    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def save_base64(data_base64, path):

    data = base64.b64decode(data_base64)

    with open(path, "wb") as f:
        f.write(data)

payload = {

    "ref_wave": file_to_base64(
        "/data/nfs/vocals_3/44/63/446386.m4a"
    ),

    "wav_wave": file_to_base64(
        "/data/nfs/tmp/21fc4984-3e10-11f1-971f-78ac44a036ca_446386.wav"
    ),

    "sentences": [
        [16.8, 20.76]
    ]
}


resp = requests.post(
    "http://127.0.0.1:8002/render",
    json=payload,
    timeout=3600
)

res = resp.json()
print(res["results"])
save_base64(res["out_wave"][0], "oldmodel.wav")
save_base64(res["out_wave"][1], "newmodel.wav")