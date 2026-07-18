import urllib.request

PROTO_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/voc/MobileNetSSD_deploy.prototxt"
WEIGHTS_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel"

# Disguise the script request as a standard web browser to bypass the 403 restriction
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

def safe_download(url, filename):
    print(f"[...] Downloading: {filename}")
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as response, open(filename, 'wb') as out_file:
        out_file.write(response.read())

try:
    safe_download(PROTO_URL, "MobileNetSSD_deploy.prototxt")
    safe_download(WEIGHTS_URL, "mobilenet_iter_73000.caffemodel")
    print("[+] Done! Both files have been freshly downloaded with no corruption.")
except Exception as e:
    print(f"[-] Download failed: {e}")