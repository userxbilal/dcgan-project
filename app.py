import streamlit as st, torch, torch.nn as nn
from PIL import Image, ImageOps, ImageFilter
from torchvision import transforms

def down(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))

D = nn.Sequential(down(1,32), down(32,64), down(64,128), nn.Conv2d(128,1,4), nn.Flatten())
clf = nn.Sequential(nn.Flatten(), nn.Linear(128*4*4, 10))
w = torch.load("model.pt", map_location="cpu")
D.load_state_dict(w["D"]); clf.load_state_dict(w["clf"])
D.eval(); clf.eval()

def prepare(img):
    if img.resize((1,1)).getpixel((0,0)) > 127:
        img = ImageOps.invert(img)
    low, high = img.getextrema()
    if high - low < 30:          # blank image
        return None
    img = ImageOps.autocontrast(img)
    box = img.point(lambda p: 255 if p > 50 else 0).getbbox()
    if box is None:
        return None
    d = ImageOps.contain(img.crop(box), (200, 200))
    d = ImageOps.expand(d, 20, fill=0).filter(ImageFilter.MaxFilter(15))
    d.thumbnail((20, 20))
    out = Image.new("L", (28, 28), 0)
    out.paste(d, ((28 - d.width) // 2, (28 - d.height) // 2))
    return out

st.title("DCGAN Digit Detector and Classifier")
file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])

if file:
    # Validation 1: file size
    if file.size > 5 * 1024 * 1024:
        st.error("File is too large. Maximum size is 5 MB.")
        st.stop()

    # Validation 2: broken or fake image file
    try:
        img = Image.open(file).convert("RGBA")
        bg = Image.new("RGBA", img.size, "white")   # fix transparent images
        img = Image.alpha_composite(bg, img).convert("L")
    except Exception:
        st.error("This is not a valid image.")
        st.stop()

    st.image(img, width=200)
    digit = prepare(img)

    # Validation 3: blank image
    if digit is None:
        st.warning("No digit found. Please upload a clearer image.")
        st.stop()

    st.image(digit, width=100, caption="What the model sees")
    tf = transforms.Compose([transforms.Resize((32,32)), transforms.ToTensor(),
                             transforms.Normalize((0.5,), (0.5,))])
    x = tf(digit).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(clf(D[:3](x)), 1)[0]
        score = torch.sigmoid(D(x)).item()

    st.subheader("Image Classification")
    st.write("Predicted digit:", probs.argmax().item())
    st.write("Confidence:", f"{probs.max().item():.1%}")
    # Validation 4: low confidence
    if probs.max().item() < 0.6:
        st.warning("The model is not sure. Please write the digit more clearly.")
    st.bar_chart(probs.numpy())

    st.subheader("Real / Fake Detection")
    st.write("Real score:", round(score, 3))
