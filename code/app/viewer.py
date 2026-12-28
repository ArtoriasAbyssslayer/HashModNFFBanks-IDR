"""Draws a mesh into an OpenGL texture that ImGui can show. Plain OpenGL 3.3, so it works
the same on AMD, NVIDIA and Intel."""
import numpy as np
import trimesh
from OpenGL import GL

VERTEX = """#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
uniform mat4 view_projection;
out vec3 n;
void main() { n = normal; gl_Position = view_projection * vec4(position, 1.0); }
"""
FRAGMENT = """#version 330 core
in vec3 n;
uniform vec3 to_camera;
out vec4 colour;
void main() {
    float light = abs(dot(normalize(n), to_camera));
    colour = vec4(vec3(0.80, 0.82, 0.86) * (0.25 + 0.75 * light), 1.0);
}
"""


def make_texture(pixels=None, size=None):
    """RGB texture from an (h, w, 3) uint8 array, or an empty one of size (w, h)."""
    texture = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
    for name in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
        GL.glTexParameteri(GL.GL_TEXTURE_2D, name, GL.GL_LINEAR)
    for name in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
        GL.glTexParameteri(GL.GL_TEXTURE_2D, name, GL.GL_CLAMP_TO_EDGE)
    if pixels is not None:
        size = (pixels.shape[1], pixels.shape[0])
        pixels = np.ascontiguousarray(pixels)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, size[0], size[1], 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, pixels)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return int(texture)


def orbit_matrix(yaw, pitch, distance, target, aspect):
    """View-projection for a camera circling the target, z up. Also returns the direction to it."""
    to_camera = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    view = np.eye(4)
    view[:3, :3] = np.stack([right, np.cross(to_camera, right), to_camera])
    view[:3, 3] = -view[:3, :3] @ (target + distance * to_camera)
    near, far, f = 0.01 * distance, 10 * distance, 1 / np.tan(np.radians(20))
    projection = np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                           [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])
    return projection @ view, to_camera


class MeshViewer:
    def __init__(self):
        self.yaw, self.pitch, self.zoom = 0.6, 0.3, 1.0
        self.centre, self.radius = np.zeros(3), 1.0
        self.count = 0
        self.size = None
        self.program = None

    def _setup(self):
        self.program = GL.glCreateProgram()
        for kind, source in ((GL.GL_VERTEX_SHADER, VERTEX), (GL.GL_FRAGMENT_SHADER, FRAGMENT)):
            shader = GL.glCreateShader(kind)
            GL.glShaderSource(shader, source)
            GL.glCompileShader(shader)
            if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
                raise RuntimeError(GL.glGetShaderInfoLog(shader))
            GL.glAttachShader(self.program, shader)
        GL.glLinkProgram(self.program)
        self.vao = GL.glGenVertexArrays(1)
        self.vertices, self.faces = GL.glGenBuffers(2)
        self.framebuffer = GL.glGenFramebuffers(1)

    def load(self, path):
        first = self.count == 0
        mesh = trimesh.load(path, process=False)
        if self.program is None:
            self._setup()
        # undo the y-up rotation that exported previews carry
        points = mesh.vertices @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        normals = mesh.vertex_normals @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        data = np.hstack([points, normals]).astype(np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vertices)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.faces)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, faces.nbytes, faces, GL.GL_DYNAMIC_DRAW)
        import ctypes
        for index, offset in ((0, 0), (1, 12)):
            GL.glEnableVertexAttribArray(index)
            GL.glVertexAttribPointer(index, 3, GL.GL_FLOAT, False, 24, ctypes.c_void_p(offset))
        GL.glBindVertexArray(0)
        self.count = faces.size
        if first:  # keep the user's framing when the surface updates
            self.centre = (points.min(0) + points.max(0)) / 2
            self.radius = max(np.linalg.norm(points - self.centre, axis=1).max(), 1e-3)

    def clear(self):
        self.count = 0

    def _resize(self, size):
        if self.size:
            GL.glDeleteTextures(1, [self.texture])
            GL.glDeleteRenderbuffers(1, [self.depth])
        self.size = size
        self.texture = make_texture(size=size)
        self.depth = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.depth)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, *size)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.texture, 0)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.depth)

    def render(self, width, height):
        """Draw at this size and return the texture id. Leaves ImGui's OpenGL state as it was."""
        size = (max(1, int(width)), max(1, int(height)))
        bound = GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING)
        viewport = GL.glGetIntegerv(GL.GL_VIEWPORT)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.framebuffer)
        if size != self.size:
            self._resize(size)
        GL.glViewport(0, 0, *size)
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glClearColor(0.10, 0.11, 0.13, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        matrix, to_camera = orbit_matrix(self.yaw, self.pitch, 3.2 * self.radius * self.zoom, self.centre, size[0] / size[1])
        GL.glUseProgram(self.program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self.program, "view_projection"), 1, True, matrix.astype(np.float32))
        GL.glUniform3f(GL.glGetUniformLocation(self.program, "to_camera"), *to_camera)
        GL.glBindVertexArray(self.vao)
        GL.glDrawElements(GL.GL_TRIANGLES, self.count, GL.GL_UNSIGNED_INT, None)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, bound)
        GL.glViewport(*viewport)
        return self.texture

    def drag(self, dx, dy):
        self.yaw -= 0.01 * dx
        self.pitch = float(np.clip(self.pitch + 0.01 * dy, -1.5, 1.5))

    def scroll(self, amount):
        self.zoom = float(np.clip(self.zoom * 0.9 ** amount, 0.2, 5))
