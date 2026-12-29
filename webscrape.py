import requests
from bs4 import BeautifulSoup

# Target Wikipedia URL
url = "https://en.wikipedia.org/wiki/Python_(programming_language)"

headers = {
    "User-Agent": "DataScraperBot/1.0 (educational inquiry; contact@example.com)"
}

print("Fetching Wikipedia page...")
response = requests.get(url, headers=headers)

if response.status_code == 200:
    soup = BeautifulSoup(response.text, "html.parser")

    # 1. Extract Article Title
    title = soup.find("h1", id="firstHeading").text.strip()

    # 2. Extract Sidebar / Infobox Data
    infobox_summary = []
    infobox = soup.find("table", class_="infobox")
    if infobox:
        for row in infobox.find_all("tr"):
            th = row.find("th")
            td = row.find("td")
            if th and td:
                key = th.text.strip()
                val = td.text.strip().replace("\n", " ")
                infobox_summary.append(f"{key}: {val}")

    # 3. Extract Main Article Sections and Paragraphs
    body = soup.find("div", id="bodyContent")
    structured_content = []

    # Iterate through main headings and paragraphs in order
    for element in body.find_all(["h2", "h3", "p"]):
        # Remove edit button text from headings
        if element.name in ["h2", "h3"]:
            heading_text = element.text.replace("[edit]", "").strip()
            # Exclude unwanted tail sections like References, See also, etc.
            if heading_text in ["References", "External links", "Further reading", "See also"]:
                break
            structured_content.append(
                f"\n\n{'=' * 5} {heading_text.upper()} {'=' * 5}")
        elif element.name == "p":
            p_text = element.text.strip()
            if p_text:  # Exclude empty paragraphs
                structured_content.append(p_text)

    # 4. Save Output to Text File
    output_filename = "wikipedia_python_full.txt"
    with open(output_filename, "w", encoding="utf-8") as file:
        file.write(f"=== {title} ===\n\n")

        file.write("--- QUICK INFOBOX FACTS ---\n")
        file.write("\n".join(infobox_summary))
        file.write("\n\n" + "-" * 40 + "\n")

        file.write("--- MAIN CONTENT ---\n")
        file.write("\n\n".join(structured_content))

    print(f"\nSuccess! Scraped {len(structured_content)} sections/paragraphs.")
    print(f"Full output saved to: {output_filename}")

else:
    print(f"Failed to fetch page. Status code: {response.status_code}")
