import math


class Object3D:

    def __init__(
        self,
        shape,
        position=(0, 0, 0),
        rotation=(0, 0, 0),
        scale=1.0,
        color=(0, 255, 100)
    ):

        self.shape = shape

        self.x = position[0]
        self.y = position[1]
        self.z = position[2]

        self.rotation_x = rotation[0]
        self.rotation_y = rotation[1]
        self.rotation_z = rotation[2]

        self.scale = scale
        self.color = color

        self.selected = False

        self.width = 1
        self.height = 1
        self.depth = 1

        self.points = []

    # -------------------------
    # MOVE
    # -------------------------

    def move(self, dx, dy, dz):
        self.x += dx
        self.y += dy
        self.z += dz

    # -------------------------
    # ROTATE
    # -------------------------

    def rotate(self, dx, dy, dz):

        self.rotation_x += dx
        self.rotation_y += dy
        self.rotation_z += dz

    # -------------------------
    # SCALE
    # -------------------------

    def resize(self, amount):

        self.scale += amount

        if self.scale < 0.2:
            self.scale = 0.2

    # -------------------------
    # COLOR
    # -------------------------

    def change_color(self, new_color):

        self.color = new_color

    # -------------------------
    # SELECT
    # -------------------------

    def select(self):

        self.selected = True

    def deselect(self):

        self.selected = False

    # -------------------------
    # ROTATE POINT
    # -------------------------

    def rotate_point(self, point):

        x, y, z = point

        # X rotation
        rx = math.radians(self.rotation_x)

        y1 = y * math.cos(rx) - z * math.sin(rx)
        z1 = y * math.sin(rx) + z * math.cos(rx)

        y = y1
        z = z1

        # Y rotation
        ry = math.radians(self.rotation_y)

        x1 = x * math.cos(ry) + z * math.sin(ry)
        z1 = -x * math.sin(ry) + z * math.cos(ry)

        x = x1
        z = z1

        # Z rotation
        rz = math.radians(self.rotation_z)

        x1 = x * math.cos(rz) - y * math.sin(rz)
        y1 = x * math.sin(rz) + y * math.cos(rz)

        x = x1
        y = y1

        return (x, y, z)

    # -------------------------
    # TRANSFORM POINT
    # -------------------------

    def transform_point(self, point):

        x, y, z = point

        # Scale
        x *= self.scale
        y *= self.scale
        z *= self.scale

        # Rotation
        x, y, z = self.rotate_point((x, y, z))

        # Position
        x += self.x
        y += self.y
        z += self.z

        return (x, y, z)