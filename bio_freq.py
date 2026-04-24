species = [
    "Snow Crab",
    "Acadian Hermit Crab",
    "Western Atlantic Hairy Hermit Crab",
    "European Green Crab",
    "Rock Crab",
    "Jonah Crab",
    "Spiny Sunstar",
    "Sea Urchin",
    "Boreal Sea Star",
    "Daisy Brittle Star",
]

counts = []
print("请依次输入每种生物的观察次数：")
for name in species:
    while True:
        try:
            n = int(input(f"  {name}: "))
            if n < 0:
                print("  次数不能为负数，请重新输入。")
                continue
            counts.append(n)
            break
        except ValueError:
            print("  请输入整数。")

total = sum(counts)
print()
if total == 0:
    print("总观察次数为 0，无法计算频率。")
else:
    print(f"{'生物':<16} {'次数':>6} {'频率':>8}")
    print("-" * 34)
    for name, count in zip(species, counts):
        freq = count / total * 100
        print(f"{name:<16} {count:>6} {freq:>7.2f}%")
    print("-" * 34)
    print(f"{'合计':<16} {total:>6} {'100.00%':>8}")
