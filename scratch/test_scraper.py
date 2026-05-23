import requests

country = "id"
page = 1
url = f"https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id=1330123889/sortby=mostrecent/json"
print("Requesting URL:", url)

try:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    response = requests.get(url, headers=headers, timeout=10)
    print("Response Status Code:", response.status_code)
    print("Response Headers:", response.headers)
    if response.status_code == 200:
        json_data = response.json()
        feed = json_data.get('feed', {})
        entries = feed.get('entry', [])
        print("Number of entries found:", len(entries))
        if entries:
            print("First entry sample:", entries[0])
    else:
        print("Response body:", response.text[:500])
except Exception as e:
    print("Error occurred:", e)
