import math
import sys
import glfw
import numpy as np
from OpenGL.GL import *

P = 400
MAX_ITER = 200
SMOOTHING = 0.25
MIN_ZOOM, MAX_ZOOM = 0.1, 1e12

WIDTH, HEIGHT = 800, 600

class Mode:
    MANDEL = 0
    JULIA  = 1
    KOCH   = 2

PALETTE = np.array([
     0/255,   7/255, 100/255,
    32/255, 107/255, 203/255,
   237/255, 255/255, 255/255,
   255/255, 170/255,   0/255,
     0/255,   2/255,   0/255
], dtype=np.float32)

class ShaderProgram:
    def __init__(self, vert_src: str, frag_src: str):
        self.id = glCreateProgram()
        vs = self._compile(GL_VERTEX_SHADER, vert_src)
        fs = self._compile(GL_FRAGMENT_SHADER, frag_src)
        glAttachShader(self.id, vs)
        glAttachShader(self.id, fs)
        glLinkProgram(self.id)
        ok = glGetProgramiv(self.id, GL_LINK_STATUS)
        if not ok:
            log = glGetProgramInfoLog(self.id).decode()
            raise RuntimeError(f"Program link error:\n{log}")
        glDeleteShader(vs)
        glDeleteShader(fs)

    @staticmethod
    def _compile(kind, src: str):
        sh = glCreateShader(kind)
        glShaderSource(sh, src)
        glCompileShader(sh)
        ok = glGetShaderiv(sh, GL_COMPILE_STATUS)
        if not ok:
            log = glGetShaderInfoLog(sh).decode()
            typ = "VERT" if kind == GL_VERTEX_SHADER else "FRAG"
            raise RuntimeError(f"{typ} shader compile error:\n{log}")
        return sh

    def uniform(self, name: str) -> int:
        return glGetUniformLocation(self.id, name)

VERT_SRC = """
#version 120
attribute vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
"""

FRAG_SRC = """
#version 120
precision highp float;

uniform vec2  uRes;
uniform float uZoom;
uniform vec2  uOff;      // offsetX/offsetY в "индексах" (как в Java)
uniform int   uMode;     // 0 = Mandelbrot, 1 = Julia
uniform vec2  uC;        // параметр c для Julia
uniform int   uMaxIter;
uniform vec3  uPal[5];

const float P = 400.0;

vec3 paletteColor(float iterF) {
    float t = (iterF / float(uMaxIter)) * 5.0;
    float f = fract(t);
    int idx = int(floor(t));
    vec3 c0; vec3 c1;
    if      (idx <= 0) { c0 = uPal[0]; c1 = uPal[1]; }
    else if (idx == 1) { c0 = uPal[1]; c1 = uPal[2]; }
    else if (idx == 2) { c0 = uPal[2]; c1 = uPal[3]; }
    else if (idx == 3) { c0 = uPal[3]; c1 = uPal[4]; }
    else               { c0 = uPal[4]; c1 = uPal[0]; }
    return mix(c0, c1, f);
}

void main() {
    // экран -> NDC [-1..1]
    vec2 ndc = vec2(
        (gl_FragCoord.x / uRes.x) * 2.0 - 1.0,
        (gl_FragCoord.y / uRes.y) * 2.0 - 1.0
    );

    // инверсия Java-матрицы: translate(-off/P) + scale(zoom)
    float dx = ndc.x / uZoom + uOff.x / P;
    float dy = ndc.y / uZoom + uOff.y / P;

    // индексы -> комплексная плоскость (ровно как в Java calc)
    float a = dx * 3.5 - 2.0;
    float b = dy * 2.5 - 1.0;

    vec2 z, c;
    if (uMode == 0) {      // Mandelbrot
        z = vec2(0.0, 0.0);
        c = vec2(a, b);
    } else {               // Julia
        z = vec2(a, b);
        c = uC;
    }

    int i;
    float nu = 0.0;
    for (i = 0; i < uMaxIter; i++) {
        float zr2 = z.x*z.x - z.y*z.y;
        float zi2 = 2.0*z.x*z.y;
        z = vec2(zr2 + c.x, zi2 + c.y);
        float r2 = dot(z,z);
        if (r2 > 4.0) {
            nu = 1.0 - log(log(sqrt(r2))) / log(2.0); // continuous coloring
            break;
        }
    }

    if (i == uMaxIter) {
        gl_FragColor = vec4(0.0,0.0,0.0,1.0);
    } else {
        float itf = float(i) + nu;
        gl_FragColor = vec4(paletteColor(itf), 1.0);
    }
}
"""

class App:
    def __init__(self):
        if not glfw.init():
            raise RuntimeError("Unable to initialize GLFW")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)

        self.window = glfw.create_window(WIDTH, HEIGHT, "Фракталы", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Failed to create GLFW window")

        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        self.fb_w, self.fb_h = glfw.get_framebuffer_size(self.window)
        glViewport(0, 0, self.fb_w, self.fb_h)

        self.offsetX = 0.0
        self.offsetY = 0.0
        self.zoom = 1.0
        self.targetZoom = self.zoom

        self.dragging = False
        self.lastX = 0.0
        self.lastY = 0.0

        self.mouseX = self.fb_w / 2.0
        self.mouseY = self.fb_h / 2.0

        self.scrollDelta = 0.0
        self.scrollPending = False

        self.cursorLocked = False
        self.lockedFractalX = 0.0
        self.lockedFractalY = 0.0
        self.lockNdcX = 0.0
        self.lockNdcY = 0.0

        self.mode = Mode.MANDEL
        self.juliaC = complex(-0.5251993, 0.5251993)
        self.pickC = False
        self.kochOrder = 5

        glfw.set_window_title(self.window, "Фракталы")
        glfw.set_cursor_pos_callback(self.window, self.on_cursor)
        glfw.set_mouse_button_callback(self.window, self.on_mouse_button)
        glfw.set_scroll_callback(self.window, self.on_scroll)
        glfw.set_key_callback(self.window, self.on_key)
        glfw.set_framebuffer_size_callback(self.window, self.on_fb_resize)

        self._init_gl()

        glfw.show_window(self.window)

    def _init_gl(self):
        glClearColor(0.0, 0.0, 0.0, 1.0)

        self.prog = ShaderProgram(VERT_SRC, FRAG_SRC)
        self.uRes     = glGetUniformLocation(self.prog.id, "uRes")
        self.uZoom    = glGetUniformLocation(self.prog.id, "uZoom")
        self.uOff     = glGetUniformLocation(self.prog.id, "uOff")
        self.uMode    = glGetUniformLocation(self.prog.id, "uMode")
        self.uC       = glGetUniformLocation(self.prog.id, "uC")
        self.uMaxIter = glGetUniformLocation(self.prog.id, "uMaxIter")
        self.uPal     = glGetUniformLocation(self.prog.id, "uPal[0]")

        self.vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        tri = np.array([-1.0, -1.0,  3.0, -1.0,  -1.0, 3.0], dtype=np.float32)
        glBufferData(GL_ARRAY_BUFFER, tri.nbytes, tri, GL_STATIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def on_fb_resize(self, win, w, h):
        self.fb_w, self.fb_h = int(w), int(h)
        glViewport(0, 0, self.fb_w, self.fb_h)

    def on_cursor(self, win, x, y):
        self.mouseX, self.mouseY = x, y
        if self.dragging and glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            dx = x - self.lastX
            dy = y - self.lastY
            self.offsetX -= dx / self.zoom
            self.offsetY += dy / self.zoom
            self.lastX, self.lastY = x, y
            if self.cursorLocked:
                self.lockedFractalX -= dx / self.zoom
                self.lockedFractalY += dy / self.zoom
        else:
            self.dragging = False

    def on_mouse_button(self, win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            if action == glfw.PRESS:
                self.dragging = True
                self.lastX, self.lastY = glfw.get_cursor_pos(win)

                if self.pickC and self.mode == Mode.MANDEL:
                    px = (self.lastX / self.fb_w - 0.5) * 2.0
                    py = (self.lastY / self.fb_h - 0.5) * 2.0
                    dx = px / self.zoom + self.offsetX / P
                    dy = py / self.zoom + self.offsetY / P
                    a = dx * 3.5 - 2.0
                    b = dy * 2.5 - 1.0
                    self.juliaC = complex(a, b)
                    self.mode = Mode.JULIA
                    self.pickC = False
            elif action == glfw.RELEASE:
                self.dragging = False

    def on_scroll(self, win, xoff, yoff):
        if abs(yoff) < 0.01:
            return
        self.scrollDelta += yoff
        self.scrollPending = True

    def on_key(self, win, key, sc, action, mods):
        if action == glfw.RELEASE:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            return
        if key == glfw.KEY_1: self.mode = Mode.MANDEL
        elif key == glfw.KEY_2: self.mode = Mode.JULIA
        elif key == glfw.KEY_3: self.mode = Mode.KOCH
        elif key == glfw.KEY_J and self.mode == Mode.MANDEL: self.pickC = True
        elif key == glfw.KEY_O and self.mode == Mode.KOCH: self.kochOrder = min(10, self.kochOrder + 1)
        elif key == glfw.KEY_P and self.mode == Mode.KOCH: self.kochOrder = max(0,  self.kochOrder - 1)
        elif key == glfw.KEY_R:
            self.offsetX = self.offsetY = 0.0
            self.zoom = self.targetZoom = 1.0
            self.cursorLocked = False

    def run(self):
        while not glfw.window_should_close(self.window):
            glClear(GL_COLOR_BUFFER_BIT)

            if self.scrollPending:
                factor = pow(1.1, self.scrollDelta)
                newTarget = self.zoom * factor
                self.targetZoom = max(MIN_ZOOM, min(newTarget, MAX_ZOOM))

                px = (self.mouseX / self.fb_w - 0.5) * 2.0
                py = (self.mouseY / self.fb_h - 0.5) * 2.0
                self.lockNdcX = px
                self.lockNdcY = py
                self.lockedFractalX = px * P / self.zoom + self.offsetX
                self.lockedFractalY = py * P / self.zoom + self.offsetY
                self.cursorLocked = True

                self.scrollDelta = 0.0
                self.scrollPending = False

            if abs(self.zoom - self.targetZoom) > abs(self.targetZoom) * 1e-6:
                self.zoom += (self.targetZoom - self.zoom) * SMOOTHING
                if self.cursorLocked:
                    self.offsetX = self.lockedFractalX - self.lockNdcX * P / self.zoom
                    self.offsetY = self.lockedFractalY - self.lockNdcY * P / self.zoom
            else:
                self.zoom = self.targetZoom
                self.cursorLocked = False

            if self.mode in (Mode.MANDEL, Mode.JULIA):
                self.draw_fractal(self.mode)
            else:
                self.draw_koch()

            glfw.swap_buffers(self.window)
            glfw.poll_events()

        glfw.terminate()

    def draw_fractal(self, mode_flag: int):
        glUseProgram(self.prog.id)

        glUniform2f(self.uRes, float(self.fb_w), float(self.fb_h))
        glUniform1f(self.uZoom, float(self.zoom))
        glUniform2f(self.uOff, float(self.offsetX), float(self.offsetY))
        glUniform1i(self.uMode, mode_flag)
        glUniform2f(self.uC, float(self.juliaC.real), float(self.juliaC.imag))
        glUniform1i(self.uMaxIter, int(MAX_ITER))
        glUniform3fv(self.uPal, 5, PALETTE.ctypes.data_as(np.ctypeslib.ndpointer(dtype=np.float32)))

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        loc = glGetAttribLocation(self.prog.id, b"aPos")
        glEnableVertexAttribArray(loc)
        glVertexAttribPointer(loc, 2, GL_FLOAT, GL_FALSE, 0, None)

        glDrawArrays(GL_TRIANGLES, 0, 3)

        glDisableVertexAttribArray(loc)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glUseProgram(0)

    def draw_koch(self):
        pts = self.koch_points(self.kochOrder, side=2.0)

        glColor3f(1.0, 1.0, 1.0)
        glBegin(GL_LINE_STRIP)
        for x, y in pts:
            tx = (x - self.offsetX / P) * self.zoom
            ty = (y - self.offsetY / P) * self.zoom
            glVertex2f(tx, ty)
        glEnd()

    @staticmethod
    def koch_points(order: int, side: float = 2.0):
        """Возвращает ломаную снежинки Коха в НОРМИРОВАННЫХ координатах [-1..1]"""
        h = math.sqrt(3) / 2 * side
        poly = [
            (-1.0, -h/3),
            (+1.0, -h/3),
            ( 0.0, +2*h/3),
            (-1.0, -h/3),
        ]
        for _ in range(order):
            out = []
            for i in range(len(poly) - 1):
                ax, ay = poly[i]
                bx, by = poly[i+1]
                vx, vy = (bx - ax) / 3.0, (by - ay) / 3.0
                rx, ry = 0.5, math.sqrt(3) / 2.0   # +60°
                p1 = (ax, ay)
                p2 = (ax + vx, ay + vy)
                p3 = (ax + vx + (vx*rx - vy*ry), ay + vy + (vx*ry + vy*rx))
                p4 = (ax + 2*vx, ay + 2*vy)
                p5 = (bx, by)
                if not out: out.append(p1)
                out.extend([p2, p3, p4, p5])
            poly = out
        return poly

if __name__ == "__main__":
    try:
        App().run()
    except Exception as e:
        print("Ошибка:", e, file=sys.stderr)
        raise
