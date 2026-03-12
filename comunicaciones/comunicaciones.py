import reflex as rx
import numpy as np
import cv2
import io
import base64
from PIL import Image


# ── Helpers ───────────────────────────────────────────────────────────────────

def pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def numpy_to_b64(arr: np.ndarray) -> str:
    return pil_to_b64(Image.fromarray(arr))


PRESETS = {
    "Rojo":           {"h1": 0,   "s1": 120, "v1": 70,  "h2": 10,  "s2": 255, "v2": 255, "doble": True,  "h1b": 170, "s1b": 120, "v1b": 70,  "h2b": 179, "s2b": 255, "v2b": 255},
    "Naranja":        {"h1": 10,  "s1": 100, "v1": 100, "h2": 25,  "s2": 255, "v2": 255, "doble": False},
    "Amarillo-Verde": {"h1": 25,  "s1": 80,  "v1": 80,  "h2": 45,  "s2": 255, "v2": 255, "doble": False},
    "Verde":          {"h1": 45,  "s1": 80,  "v1": 80,  "h2": 90,  "s2": 255, "v2": 255, "doble": False},
    "Azul":           {"h1": 90,  "s1": 60,  "v1": 60,  "h2": 130, "s2": 255, "v2": 255, "doble": False},
    "Violeta":        {"h1": 130, "s1": 60,  "v1": 60,  "h2": 170, "s2": 255, "v2": 255, "doble": False},
    "Blanco":         {"h1": 0,   "s1": 0,   "v1": 180, "h2": 179, "s2": 40,  "v2": 255, "doble": False},
    "Negro":          {"h1": 0,   "s1": 0,   "v1": 0,   "h2": 179, "s2": 255, "v2": 50,  "doble": False},
}


# ── State ─────────────────────────────────────────────────────────────────────

class State(rx.State):
    img_original:   str = ""
    img_mascara:    str = ""
    img_segmentada: str = ""
    img_bytes:      bytes = b""

    h1: int = 0;   s1: int = 100; v1: int = 100
    h2: int = 10;  s2: int = 255; v2: int = 255

    doble_rango: bool = False
    h1b: int = 170; s1b: int = 120; v1b: int = 70
    h2b: int = 179; s2b: int = 255; v2b: int = 255

    procesando: bool = False

    async def handle_upload(self, files: list[rx.UploadFile]):
        self.procesando = True
        yield
        for f in files:
            self.img_bytes = await f.read()
            img = Image.open(io.BytesIO(self.img_bytes)).convert("RGB")
            self.img_original = pil_to_b64(img)
        self.procesando = False
        yield
        await self.segmentar()

    async def segmentar(self):
        if not self.img_bytes:
            return
        self.procesando = True
        yield

        arr = np.frombuffer(self.img_bytes, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        lower = np.array([self.h1, self.s1, self.v1])
        upper = np.array([self.h2, self.s2, self.v2])
        mask = cv2.inRange(hsv, lower, upper)

        if self.doble_rango:
            lower2 = np.array([self.h1b, self.s1b, self.v1b])
            upper2 = np.array([self.h2b, self.s2b, self.v2b])
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower2, upper2))

        seg_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

        self.img_mascara    = numpy_to_b64(mask)
        self.img_segmentada = numpy_to_b64(cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2RGB))
        self.procesando = False

    async def aplicar_preset(self, nombre: str):
        p = PRESETS[nombre]
        self.h1 = p["h1"]; self.s1 = p["s1"]; self.v1 = p["v1"]
        self.h2 = p["h2"]; self.s2 = p["s2"]; self.v2 = p["v2"]
        self.doble_rango = p.get("doble", False)
        if self.doble_rango:
            self.h1b = p["h1b"]; self.s1b = p["s1b"]; self.v1b = p["v1b"]
            self.h2b = p["h2b"]; self.s2b = p["s2b"]; self.v2b = p["v2b"]
        yield
        await self.segmentar()

    def set_h1(self, v):  self.h1  = int(v)
    def set_s1(self, v):  self.s1  = int(v)
    def set_v1(self, v):  self.v1  = int(v)
    def set_h2(self, v):  self.h2  = int(v)
    def set_s2(self, v):  self.s2  = int(v)
    def set_v2(self, v):  self.v2  = int(v)
    def set_h1b(self, v): self.h1b = int(v)
    def set_s1b(self, v): self.s1b = int(v)
    def set_v1b(self, v): self.v1b = int(v)
    def set_h2b(self, v): self.h2b = int(v)
    def set_s2b(self, v): self.s2b = int(v)
    def set_v2b(self, v): self.v2b = int(v)
    def toggle_doble(self, v): self.doble_rango = v


# ── UI helpers ────────────────────────────────────────────────────────────────

def slider_fila(label: str, valor, max_val: int, on_change, color: str):
    return rx.hstack(
        rx.text(label, width="30px", font_size="13px", font_weight="bold", color=color),
        rx.slider(
            default_value=valor, min=0, max=max_val, step=1,
            on_change=on_change, width="190px",
        ),
        rx.text(valor, width="30px", font_size="12px", text_align="right"),
        align="center", spacing="2",
    )


def panel_hsv(titulo, h, s, v, h_set, s_set, v_set):
    return rx.vstack(
        rx.text(titulo, font_size="12px", font_weight="bold", color="#4a5568"),
        slider_fila("H", h, 179, h_set, "#d97706"),
        slider_fila("S", s, 255, s_set, "#059669"),
        slider_fila("V", v, 255, v_set, "#7c3aed"),
        spacing="2", padding="12px",
        border="1px solid #e2e8f0", border_radius="8px", background="white",
    )


def tarjeta_img(titulo: str, src: str):
    return rx.vstack(
        rx.text(titulo, font_weight="bold", font_size="14px"),
        rx.image(src=src, width="100%", max_width="300px",
                 border_radius="8px", border="2px solid #cbd5e0"),
        align="center", spacing="2",
    )


# ── Página ────────────────────────────────────────────────────────────────────

def index():
    return rx.box(
        rx.vstack(
            rx.heading(" Segmentación de Color HSV", size="6"),
            rx.text(
                "Sube una imagen → elige un color → ve solo ese color aislado",
                color="gray", font_size="14px",
            ),

            # Upload
            rx.upload(
                rx.vstack(
                    rx.icon("image", size=36, color="#888"),
                    rx.text("Arrastra o haz clic para subir imagen"),
                    rx.text("JPG · PNG · BMP", font_size="11px", color="#aaa"),
                    align="center", padding="24px",
                ),
                id="up1",
                accept={"image/*": [".jpg", ".jpeg", ".png", ".bmp", ".webp"]},
                border="2px dashed #bbb", border_radius="12px",
                width="100%", max_width="460px", cursor="pointer",
                _hover={"border_color": "#555"},
            ),
            rx.button(
                " Subir y procesar",
                on_click=State.handle_upload(rx.upload_files(upload_id="up1")),
                loading=State.procesando,
                color_scheme="blue", size="3",
            ),

            # Presets
            rx.cond(
                State.img_original != "",
                rx.vstack(
                    rx.text("⚡ Colores predefinidos", font_weight="bold", font_size="14px"),
                    rx.flex(
                        *[
                            rx.button(
                                nombre,
                                on_click=State.aplicar_preset(nombre),
                                size="2", variant="outline", color_scheme="gray",
                            )
                            for nombre in PRESETS
                        ],
                        wrap="wrap", gap="8px", justify="center",
                    ),
                    align="center", spacing="3",
                ),
            ),

            # Controles HSV manuales
            rx.cond(
                State.img_original != "",
                rx.vstack(
                    rx.text(" Ajuste manual de rangos HSV", font_weight="bold", font_size="15px"),
                    rx.flex(
                        panel_hsv("Límite inferior",
                                  State.h1, State.s1, State.v1,
                                  State.set_h1, State.set_s1, State.set_v1),
                        panel_hsv("Límite superior",
                                  State.h2, State.s2, State.v2,
                                  State.set_h2, State.set_s2, State.set_v2),
                        gap="16px", wrap="wrap", justify="center",
                    ),
                    rx.hstack(
                        rx.switch(checked=State.doble_rango, on_change=State.toggle_doble),
                        rx.text("Doble rango (requerido para el Rojo)", font_size="13px"),
                        align="center",
                    ),
                    rx.cond(
                        State.doble_rango,
                        rx.flex(
                            panel_hsv("2do Límite inferior",
                                      State.h1b, State.s1b, State.v1b,
                                      State.set_h1b, State.set_s1b, State.set_v1b),
                            panel_hsv("2do Límite superior",
                                      State.h2b, State.s2b, State.v2b,
                                      State.set_h2b, State.set_s2b, State.set_v2b),
                            gap="16px", wrap="wrap", justify="center",
                        ),
                    ),
                    rx.button(
                        " Aplicar segmentación",
                        on_click=State.segmentar,
                        color_scheme="green", size="3",
                    ),
                    align="center", spacing="4", width="100%",
                ),
            ),

            # Resultados
            rx.cond(
                State.img_mascara != "",
                rx.vstack(
                    rx.divider(width="100%"),
                    rx.heading("Resultado", size="4"),
                    rx.flex(
                        tarjeta_img("🖼️ Original",   State.img_original),
                        tarjeta_img("⬛ Máscara",     State.img_mascara),
                        tarjeta_img("✂️ Segmentada", State.img_segmentada),
                        wrap="wrap", gap="24px", justify="center", width="100%",
                    ),
                    align="center", spacing="4", width="100%",
                ),
            ),

            align="center", spacing="5",
            padding="40px 20px", width="100%",
        ),
        min_height="100vh",
        background="#f7f8fa",
    )


app = rx.App()
app.add_page(index, title="Segmentación HSV")