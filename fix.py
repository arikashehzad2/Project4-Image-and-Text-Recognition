import urllib.request

# The correct, direct raw URL featuring the /voc/ subdirectory structure
url = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/voc/MobileNetSSD_deploy.prototxt"
output_file = "MobileNetSSD_deploy.prototxt"

print("[...] Downloading complete, verified prototxt...")
try:
    # Add a clean User-Agent header to make sure GitHub doesn't block the request
    req = urllib.request.Request(
        url, 
        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    )
    with urllib.request.urlopen(req) as response, open(output_file, 'wb') as out_file:
        out_file.write(response.read())
    print("[+] Done! Complete prototxt file written successfully.")
except Exception as e:
    print(f"[-] Download failed: {e}")