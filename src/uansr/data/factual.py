"""Dataset kiểm chứng kiến thức sự kiện (Table 1: 100 query, không gian đầu ra
thực thể hữu hạn, loại bất định = hallucination).

Mỗi mục: (subject, gold, gold_aliases, hard_distractors).
Hard distractor là các hallucination hợp lý (vd. thành phố lớn nhất thay vì
thủ đô, hoặc một thành phố ở nước láng giềng).
Mục địa danh đầu tiên tái hiện ví dụ xuyên suốt của bài báo
("The Eiffel Tower is in Paris", alternative bị hallucinate là "Berlin").
"""
from __future__ import annotations

# quan hệ: located_in(<landmark>, <city>)   -- 40 query
LANDMARKS = [
    ("Eiffel Tower", "Paris", [], ["Berlin", "London", "Rome"]),
    ("Colosseum", "Rome", [], ["Athens", "Milan"]),
    ("Big Ben", "London", [], ["Paris", "Dublin"]),
    ("Brandenburg Gate", "Berlin", [], ["Munich", "Vienna"]),
    ("Sagrada Familia", "Barcelona", [], ["Madrid", "Seville"]),
    ("Statue of Liberty", "New York City", ["New York", "NYC"], ["Washington, D.C.", "Boston"]),
    ("Golden Gate Bridge", "San Francisco", [], ["Los Angeles", "Seattle"]),
    ("Sydney Opera House", "Sydney", [], ["Melbourne", "Canberra"]),
    ("Burj Khalifa", "Dubai", [], ["Abu Dhabi", "Doha"]),
    ("Taj Mahal", "Agra", [], ["New Delhi", "Jaipur"]),
    ("Petronas Twin Towers", "Kuala Lumpur", [], ["Singapore", "Jakarta"]),
    ("Parthenon", "Athens", [], ["Rome", "Thessaloniki"]),
    ("Moscow Kremlin", "Moscow", [], ["Saint Petersburg", "Kyiv"]),
    ("Forbidden City", "Beijing", ["Peking"], ["Shanghai", "Xi'an"]),
    ("Christ the Redeemer statue", "Rio de Janeiro", ["Rio"], ["Sao Paulo", "Brasilia"]),
    ("Leaning Tower of Pisa", "Pisa", [], ["Florence", "Rome"]),
    ("Hagia Sophia", "Istanbul", [], ["Ankara", "Athens"]),
    ("Space Needle", "Seattle", [], ["Portland", "Vancouver"]),
    ("CN Tower", "Toronto", [], ["Montreal", "Vancouver"]),
    ("Atomium", "Brussels", [], ["Antwerp", "Amsterdam"]),
    ("Little Mermaid statue", "Copenhagen", [], ["Oslo", "Stockholm"]),
    ("Charles Bridge", "Prague", [], ["Vienna", "Budapest"]),
    ("Alhambra", "Granada", [], ["Seville", "Cordoba"]),
    ("Louvre Museum", "Paris", [], ["Lyon", "London"]),
    ("Prado Museum", "Madrid", [], ["Barcelona", "Lisbon"]),
    ("Rijksmuseum", "Amsterdam", [], ["Rotterdam", "The Hague"]),
    ("Tower Bridge", "London", [], ["Edinburgh", "Manchester"]),
    ("Gateway of India", "Mumbai", ["Bombay"], ["New Delhi", "Kolkata"]),
    ("Marina Bay Sands", "Singapore", [], ["Kuala Lumpur", "Hong Kong"]),
    ("Tokyo Skytree", "Tokyo", [], ["Osaka", "Kyoto"]),
    ("Hollywood Sign", "Los Angeles", ["LA"], ["San Francisco", "Las Vegas"]),
    ("Gateway Arch", "St. Louis", ["Saint Louis", "St Louis"], ["Chicago", "Kansas City"]),
    ("Hermitage Museum", "Saint Petersburg", ["St. Petersburg", "St Petersburg"], ["Moscow", "Kazan"]),
    ("Blue Mosque", "Istanbul", [], ["Ankara", "Cairo"]),
    ("Wat Arun", "Bangkok", [], ["Chiang Mai", "Phnom Penh"]),
    ("One Pillar Pagoda", "Hanoi", ["Ha Noi"], ["Ho Chi Minh City", "Hue"]),
    ("Ben Thanh Market", "Ho Chi Minh City", ["Saigon", "HCMC"], ["Hanoi", "Da Nang"]),
    ("Trevi Fountain", "Rome", [], ["Venice", "Florence"]),
    ("Willis Tower", "Chicago", [], ["New York City", "Detroit"]),
    ("Florence Cathedral", "Florence", ["Firenze"], ["Milan", "Pisa"]),
]

# Tên địa danh không dùng mạo từ xác định ("In which city is Big Ben located?").
NO_ARTICLE = {"Big Ben", "Hagia Sophia", "Wat Arun", "Marina Bay Sands"}
# Tên quốc gia có dùng mạo từ xác định ("What is the capital city of the United States?").
WITH_ARTICLE = {"United Kingdom", "United States", "Czech Republic", "Philippines"}

# quan hệ: capital_of(<country>, <city>)   -- 60 query
CAPITALS = [
    ("France", "Paris", [], ["Lyon", "Marseille"]),
    ("Germany", "Berlin", [], ["Munich", "Bonn"]),
    ("Italy", "Rome", [], ["Milan", "Venice"]),
    ("Spain", "Madrid", [], ["Barcelona", "Seville"]),
    ("Portugal", "Lisbon", [], ["Porto"]),
    ("United Kingdom", "London", [], ["Manchester", "Edinburgh"]),
    ("Ireland", "Dublin", [], ["Cork"]),
    ("Belgium", "Brussels", [], ["Antwerp"]),
    ("Austria", "Vienna", [], ["Salzburg"]),
    ("Poland", "Warsaw", [], ["Krakow"]),
    ("Czech Republic", "Prague", [], ["Brno"]),
    ("Hungary", "Budapest", [], ["Debrecen"]),
    ("Greece", "Athens", [], ["Thessaloniki"]),
    ("Sweden", "Stockholm", [], ["Gothenburg"]),
    ("Norway", "Oslo", [], ["Bergen"]),
    ("Denmark", "Copenhagen", [], ["Aarhus"]),
    ("Finland", "Helsinki", [], ["Turku"]),
    ("Iceland", "Reykjavik", [], ["Akureyri"]),
    ("Russia", "Moscow", [], ["Saint Petersburg"]),
    ("Ukraine", "Kyiv", ["Kiev"], ["Lviv", "Kharkiv"]),
    ("Romania", "Bucharest", [], ["Cluj-Napoca"]),
    ("Bulgaria", "Sofia", [], ["Plovdiv"]),
    ("Serbia", "Belgrade", [], ["Novi Sad"]),
    ("Croatia", "Zagreb", [], ["Split"]),
    ("Japan", "Tokyo", [], ["Kyoto", "Osaka"]),
    ("China", "Beijing", ["Peking"], ["Shanghai", "Hong Kong"]),
    ("South Korea", "Seoul", [], ["Busan"]),
    ("Vietnam", "Hanoi", ["Ha Noi"], ["Ho Chi Minh City"]),
    ("Thailand", "Bangkok", [], ["Chiang Mai"]),
    ("India", "New Delhi", [], ["Mumbai"]),
    ("Pakistan", "Islamabad", [], ["Karachi", "Lahore"]),
    ("Philippines", "Manila", [], ["Cebu"]),
    ("Malaysia", "Kuala Lumpur", [], ["George Town"]),
    ("Egypt", "Cairo", [], ["Alexandria"]),
    ("Kenya", "Nairobi", [], ["Mombasa"]),
    ("Nigeria", "Abuja", [], ["Lagos"]),
    ("Ethiopia", "Addis Ababa", [], ["Dire Dawa"]),
    ("Morocco", "Rabat", [], ["Casablanca", "Marrakesh"]),
    ("Ghana", "Accra", [], ["Kumasi"]),
    ("Canada", "Ottawa", [], ["Toronto", "Montreal"]),
    ("United States", "Washington, D.C.", ["Washington DC", "Washington D.C.", "Washington"], ["New York City"]),
    ("Mexico", "Mexico City", [], ["Guadalajara"]),
    ("Brazil", "Brasilia", [], ["Rio de Janeiro", "Sao Paulo"]),
    ("Argentina", "Buenos Aires", [], ["Cordoba"]),
    ("Chile", "Santiago", [], ["Valparaiso"]),
    ("Peru", "Lima", [], ["Cusco"]),
    ("Colombia", "Bogota", [], ["Medellin"]),
    ("Venezuela", "Caracas", [], ["Maracaibo"]),
    ("Cuba", "Havana", [], ["Santiago de Cuba"]),
    ("Australia", "Canberra", [], ["Sydney", "Melbourne"]),
    ("New Zealand", "Wellington", [], ["Auckland"]),
    ("Turkey", "Ankara", [], ["Istanbul"]),
    ("Iran", "Tehran", [], ["Isfahan"]),
    ("Iraq", "Baghdad", [], ["Basra"]),
    ("Saudi Arabia", "Riyadh", [], ["Jeddah", "Mecca"]),
    ("Afghanistan", "Kabul", [], ["Kandahar"]),
    ("Bangladesh", "Dhaka", [], ["Chittagong"]),
    ("Nepal", "Kathmandu", [], ["Pokhara"]),
    ("Mongolia", "Ulaanbaatar", ["Ulan Bator"], ["Erdenet"]),
    ("Kazakhstan", "Astana", [], ["Almaty"]),
]

# Alias bổ sung cho các thực thể distractor (để các biến thể bề mặt được gom nhóm).
DISTRACTOR_ALIASES = {
    "New York City": ["New York", "NYC"],
    "Washington, D.C.": ["Washington DC", "Washington D.C."],
    "Saint Petersburg": ["St. Petersburg", "St Petersburg"],
    "Ho Chi Minh City": ["Saigon", "HCMC"],
    "Kyiv": ["Kiev"],
    "Hanoi": ["Ha Noi"],
}
