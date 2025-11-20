import taichi as ti
import taichi.math as tm


@ti.func
def sd_sphere(p: tm.vec3, r: ti.f32):
    """
    Вычисляет знаковое расстояние до сферы.
    :param p: Точка в 3D-пространстве.
    :param r: Радиус сферы.
    :return: Знаковое расстояние до поверхности сферы.
    """
    return tm.length(p) - r


@ti.func
def sd_torus(p: tm.vec3, r: tm.vec2):
    """
    Вычисляет знаковое расстояние до тора (бублика).
    :param p: Точка в 3D-пространстве.
    :param r: Вектор tm.vec2, где r.x - главный радиус, r.y - радиус трубки.
    :return: Знаковое расстояние до поверхности тора.
    """
    q = tm.vec2(tm.length(tm.vec2(p.x, p.z)) - r.x, p.y)
    return tm.length(q) - r.y

@ti.func
def sd_plane(p: tm.vec3, n: tm.vec3, h: ti.f32):
    """
    Вычисляет знаковое расстояние до плоскости.
    :param p: Точка в 3D-пространстве.
    :param n: Нормаль плоскости (единичный вектор).
    :param h: Смещение плоскости от начала координат вдоль нормали.
    :return: Знаковое расстояние до поверхности плоскости.
    """
    return tm.dot(p, n) + h

@ti.func
def sd_cylinder(p: tm.vec3, c: tm.vec2):  # p: vec3, c: vec3
    pxz = tm.vec2(p.x, p.z)
    cxy = tm.vec2(c.x, c.y)
    return tm.length(pxz - cxy) - c.z


@ti.func
def sd_cappedcylinder(p: tm.vec3, h: ti.f32, r: ti.f32):  # p: vec3, h: ti.f32, r: ti.f32
    pxz = tm.vec2(p.x, p.z)
    d = abs(tm.vec2(tm.length(pxz), p.y)) - tm.vec2(h, r)
    return min(max(d.x, d.y), 0.0) + tm.length(max(d, 0.0))


@ti.func
def sd_cone(p: tm.vec3, c: tm.vec2, h: ti.f32):  # p: vec3, c: vec2, h: ti.f32
    """
    c is the sin / cos of the angle, h is height
    Alternatively pass q instead of(c, h), which is the
    point at the base in 2D
    """
    q = h * tm.vec2(c.x / c.y, -1.0)
    w = tm.vec2(tm.length(p.xz), p.y)
    a = w - q * tm.clamp(tm.dot(w, q) / tm.dot(q, q), 0.0, 1.0)
    b = w - q * tm.vec2(tm.clamp(w.x / q.x, 0.0, 1.0), 1.0)
    k = tm.sign(q.y)
    d = min(tm.dot(a, a), tm.dot(b, b))
    s = max(k * (w.x * q.y - w.y * q.x), k * (w.y - q.y))
    return ti.sqrt(d) * tm.sign(s)


@ti.func
def sd_ellipsoid(p: tm.vec3, r: tm.vec3):  # p: vec3, r: vec3
    pr = p / r
    k0 = tm.length(pr)
    k1 = tm.length(pr / r)
    return k0 * (k0 - 1.0) / k1


@ti.func
def op_rep(p: tm.vec3, c: tm.vec3):
    """
    Операция бесконечного повторения объекта в пространстве.
    :param p: Точка в 3D-пространстве.
    :param c: Вектор tm.vec3, размеры ячейки повторения.
    :return: Скорректированная точка внутри одной ячейки.
    """
    c_half = 0.5 * c
    return (p + c_half) % c - c_half


@ti.func
def op_replim(p: tm.vec3, c: tm.vec3, l: ti.f32):
    """
    Операция ограниченного повторения объекта в пространстве.
    :param p: Точка в 3D-пространстве.
    :param c: Вектор tm.vec3, размеры ячейки повторения.
    :param l: Максимальное количество повторений (или радиус повторения).
    :return: Скорректированная точка внутри одной из ограниченных ячеек.
    """
    return p - c * tm.clamp(ti.round(p / c), -l, l)


@ti.func
def op_cheapbend(p: tm.vec3, k: ti.f32):
    """
    Операция простого изгиба пространства.
    :param p: Точка в 3D-пространстве.
    :param k: Коэффициент изгиба.
    :return: Изогнутая точка.
    """
    alpha = k * p.x
    m = tm.rotation2d(alpha)
    q = m @ p.xy
    return tm.vec3(q.x, q.y, p.z)





@ti.func
def sd_box(p: tm.vec3, b: tm.vec3):
    """
    Вычисляет знаковое расстояние до выровненного по осям параллелепипеда (box).
    :param p: Точка в 3D-пространстве (центр параллелепипеда в начале координат).
    :param b: Вектор tm.vec3, представляющий половину размеров параллелепипеда по осям X, Y, Z.
    :return: Знаковое расстояние до поверхности параллелепипеда.
    """
    q = abs(p) - b
    return tm.length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0)


@ti.func
def sd_capsule(p: tm.vec3, a: tm.vec3, b: tm.vec3, r: ti.f32):
    """
    Вычисляет знаковое расстояние до капсулы (цилиндра с полусферическими крышками).
    :param p: Точка в 3D-пространстве.
    :param a: Конечная точка первого отрезка центральной оси капсулы.
    :param b: Конечная точка второго отрезка центральной оси капсулы.
    :param r: Радиус капсулы.
    :return: Знаковое расстояние до поверхности капсулы.
    """
    pa = p - a
    ba = b - a
    h = tm.clamp(tm.dot(pa, ba) / tm.dot(ba, ba), 0.0, 1.0)
    return tm.length(pa - ba * h) - r


@ti.func
def sd_triangle_prism(p: tm.vec3, h: tm.vec2):
    """
    Вычисляет знаковое расстояние до треугольной призмы (равносторонний треугольник в основании).
    :param p: Точка в 3D-пространстве.
    :param h: Вектор tm.vec2, где h.x - половина высоты призмы, h.y - половина длины стороны основания.
    :return: Знаковое расстояние до поверхности треугольной призмы.
    """
    q = abs(p)
    return max(q.z - h.y, max(q.x * 0.866025 + p.y * 0.5, -p.y) - h.x * 0.5)


@ti.func
def op_union(d1: ti.f32, d2: ti.f32):
    """
    Операция объединения двух SDF (минимальное расстояние).
    :param d1: Расстояние до первой фигуры.
    :param d2: Расстояние до второй фигуры.
    :return: Минимальное из двух расстояний.
    """
    return min(d1, d2)


@ti.func
def op_subtraction(d1: ti.f32, d2: ti.f32):
    """
    Операция вычитания одной SDF из другой (максимальное из расстояний).
    :param d1: Расстояние до первой фигуры (основной).
    :param d2: Расстояние до второй фигуры (вычитаемой).
    :return: Максимальное из двух расстояний.
    """
    return max(d1, -d2)


@ti.func
def op_intersection(d1: ti.f32, d2: ti.f32):
    """
    Операция пересечения двух SDF (максимальное расстояние).
    :param d1: Расстояние до первой фигуры.
    :param d2: Расстояние до второй фигуры.
    :return: Максимальное из двух расстояний.
    """
    return max(d1, d2)

@ti.func
def sd_cylinder(p: tm.vec3, h: ti.f32, r: ti.f32):
    """
    Вычисляет знаковое расстояние до цилиндра, выровненного по оси Y.
    :param p: Точка в 3D-пространстве.
    :param h: Половина высоты цилиндра.
    :param r: Радиус цилиндра.
    :return: Знаковое расстояние до цилиндра.
    """
    d = tm.vec2(p.xy.norm() - r, abs(p.z) - h)
    return tm.min(tm.max(d.x, d.y), 0.0) + d.max(0.0).norm()


