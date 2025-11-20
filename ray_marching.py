"""
Выполненные модификации

1)Перемещение камеры по сцене (включая возможность поворота камеры).
Камера теперь может перемещаться вперед/назад и в стороны,
а также вращаться по осям X и Y (рыскание и тангаж) с помощью курсора мыши и анимации по времени

2)Сфера (индекс 0) и тор (индекс 2) настроены как зеркальные объекты

3)Один из боксов (индекс 3) подвергается нелинейному преобразованию с помощью функции op_cheapbend

4)Анимированное процедурное текстурирование.
Плоскость (индекс 1) покрыта анимированной процедурной текстурой, реализованной в функции texture

5)Алгоритм затенения окружением

"""
import numpy as np
import taichi as ti
from taichi import math as tm
from gui import BaseShader
from colors import black, white, sand, sky_blue
from sdf3d import (
    sd_sphere,
    sd_torus,
    sd_plane,
    sd_box,
    sd_capsule,
    sd_triangle_prism,
    op_union,
    op_subtraction,
    op_rep,
    op_cheapbend,
    sd_cylinder,
)


# --- КОНСТАНТЫ ---
MAX_DIST = 100.0
MAX_STEPS = 200
EPS = 1e-3
INF = 1e10

# Цвета для материалов
MATERIALS = (
    np.array(
        [
            [76, 125, 18],  # 0: зеленый (сфера)
            [200, 50, 10],  # 1: красный (плоскость - текстура)
            [94, 63, 43],  # 2: коричневый (тор)
            [0, 100, 200],  # 3: синий (бокс)
            [255, 255, 0],  # 4: желтый (капсула)
            [150, 0, 150],  # 5: фиолетовый (призма)
            [0, 200, 0],    # 6: светло-зеленый (повторяющиеся сферы)
            [128, 205, 230],  # 7: фон (голубой)
        ],
        dtype=np.float32,
    )
    / 255.0
)

# --- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ TAICHI ---

@ti.func
def sd_circle(p: tm.vec2, r: ti.f32):
    """
    Вычисляет знаковое расстояние до 2D-круга.
    :param p: Точка в 2D-пространстве.
    :param r: Радиус круга.
    :return: Знаковое расстояние до окружности.
    """
    return p.norm() - r


@ti.func
def texture(uv: tm.vec2, t: ti.f32) -> tm.vec3:
    """
    Генерирует процедурную анимированную текстуру для плоскости.
    Круг пульсирует и меняет цвета.
    :param uv: 2D-координаты для текстурирования.
    :param t: Текущее время.
    :return: Цвет текстуры в данной точке.
    """
    uv /= 3.0

    # Анимированный радиус круга
    d = sd_circle(uv - tm.vec2(0.5, 0.5) * ti.sin(t * 0.5), 0.4 * (1.0 + ti.sin(t * 1.5)))

    col = tm.mix(sky_blue, sand, tm.smoothstep(0.0, 0.5, tm.fract(uv.x * 5.0) + tm.fract(uv.y * 5.0)))
    col = tm.mix(col, tm.vec3(0.0, 0.7, 0.0), tm.smoothstep(0.0, 0.2, ti.sin(uv.x * 10.0 + t)))

    col = tm.mix(col, tm.vec3(0.1, 0.1, 0.1), 1.0 - tm.exp(-8.0 * abs(d)))  # Контурная тень и блик
    col = tm.mix(col, white, tm.smoothstep(0.01, 0.0, abs(d)))  # Яркий контур

    return col


@ti.func
def rot_y(a):
    """
    Создает матрицу вращения вокруг оси Y.
    :param a: Угол вращения в радианах.
    :return: Матрица 3x3 для вращения вокруг оси Y.
    """
    c = ti.cos(a)
    s = ti.sin(a)
    return tm.mat3([[c, 0, -s], [0, 1, 0], [s, 0, c]])


@ti.func
def argmin(v: ti.template()):
    """
    Находит минимальный элемент вектора и его индекс.
    :param v: Вектор Taichi.
    :return: Кортеж (минимальное_значение, индекс_минимального_элемента).
    """
    m = v[0]
    j = 0
    for i in ti.static(range(1, len(v))):
        if v[i] < m:
            j = i
            m = v[i]
    return m, j


@ti.func
def blinn_phong(n: tm.vec3, rd: tm.vec3, ld: tm.vec3, sh: ti.f32):
    """
    Реализует модель освещения Блинна-Фонга.
    :param n: Вектор нормали поверхности.
    :param rd: Направление луча (от камеры к точке).
    :param ld: Направление от точки к источнику света (нормализованное).
    :param sh: Коэффициент блеска (shininess) материала.
    :return: диффузная_компонента, бликовая_компонента
    """
    vd = -rd  # Направление к камере
    hd = tm.normalize(ld + vd)  # Вектор полунормали
    lamb = tm.max(tm.dot(ld, n), 0.0)  # Диффузная компонента
    spec = tm.pow(tm.max(tm.dot(hd, n), 0.0), sh) # Бликовая  компонента
    return lamb, spec


class RayMarchingShader(BaseShader):
    """
    Класс шейдера для трассировки лучей, наследующий BaseShader.
    Реализует сцену с SDF-объектами, освещением, тенями,
    отражениями, анимированными текстурами и AO.
    """

    def __init__(
            self,
            title: str,
            res: tuple[int, int] | None = None,
            gamma: float = 2.2,
            max_dist: float = MAX_DIST,
            max_steps: int = MAX_STEPS,
            eps: float = EPS,
            materials: np.array = MATERIALS,
    ):
        super().__init__(title, res=res, gamma=gamma)
        self.max_dist = max_dist
        self.max_steps = max_steps
        self.eps = eps
        # Векторы для вычисления нормалей
        self.e_x = tm.vec3(self.eps, 0.0, 0.0)
        self.e_y = tm.vec3(0.0, self.eps, 0.0)

        self.e_z = tm.vec3(0.0, 0.0, self.eps)
        # Поле Taichi

        self.materials = ti.Vector.field(3, dtype=ti.f32, shape=(materials.shape[0],))
        self.materials.from_numpy(materials)

        # Поле Taichi для хранения текущего времени
        self.t = ti.field(ti.f32, shape=(1,))
    @ti.func
    def scene(self, p: tm.vec3):
        """
        Определяет геометрию всей сцены, комбинируя различные SDF.
        :param p: Точка в 3D-пространстве.
        :return: Вектор tm.vecN, где каждый компонент - это знаковое расстояние до объекта.
                 Индекс компонента соответствует индексу материала.
        """
        t = self.t[0]


        result_distances = ti.Vector.zero(dt=ti.f32, n=8)

        # Объект 0: Большая сфера
        result_distances[0] = sd_sphere(p - tm.vec3(0.0, 1.0, 0.0), 1.0)

        # Объект 1: Плоскость (земля) с анимированной текстурой
        result_distances[1] = sd_plane(p, tm.vec3(0.0, 1.0, 0.0), 0.0)

        # Объект 2: Тор (зеркальный)
        torus_pos = tm.vec3(3.0 + 2.0 * ti.sin(t * 0.5), 0.8, 0.0)
        result_distances[2] = sd_torus(p - torus_pos, tm.vec2(0.8, 0.2))

        # Объект 3:
        box_center = tm.vec3(-3.0, 0.5, 0.0)
        p_bent = op_cheapbend(p - box_center, ti.sin(t * 0.7) * 0.2 + 0.1)
        result_distances[3] = sd_box(p_bent, tm.vec3(0.5, 0.5, 0.5))

        # Объект 4:
        capsule_a = tm.vec3(0.0, 0.5, 3.0)
        capsule_b = tm.vec3(0.0, 1.5, 3.0)
        result_distances[4] = sd_capsule(p, capsule_a, capsule_b, 0.3)

        # Объект 5: Призма
        prism_center = tm.vec3(3.0, 0.5, 3.0)
        result_distances[5] = sd_triangle_prism(p - prism_center, tm.vec2(0.8, 0.5))

        # Дополнительные объекты для увеличения количества (4 сферы)
        rep_p_offset = p - tm.vec3(0.0, 0.5, -3.0)
        rep_p_grid = op_rep(rep_p_offset, tm.vec3(2.0, 0.0, 2.0))
        result_distances[6] = sd_sphere(rep_p_grid, 0.3)

        result_distances[7] = INF

        return result_distances


    @ti.func
    def dist(self, p: tm.vec3):
        """
        Вычисляет минимальное расстояние до ближайшего объекта в сцене.
        :param p: Точка в 3D-пространстве.
        :return: Минимальное знаковое расстояние.
        """
        return self.scene(p).min()

    @ti.func
    def dist_and_idx(self, p: tm.vec3):
        """
        Вычисляет минимальное расстояние и индекс ближайшего объекта в сцене.
        :param p: Точка в 3D-пространстве.
        :return: Кортеж
        """
        return argmin(self.scene(p))

    @ti.func
    def normal(self, p: tm.vec3):
        """
        Вычисляет нормаль поверхности в заданной точке методом конечных разностей.
        :param p: Точка на поверхности объекта.
        :return: Нормализованный вектор нормали.
        """
        n = self.dist(p) - tm.vec3(
            self.dist(p - self.e_x), self.dist(p - self.e_y), self.dist(p - self.e_z)
        )
        return tm.normalize(n)

    @ti.func
    def ambient_occlusion(self, p: tm.vec3, n: tm.vec3):
        """
        Вычисляет затенение окружением (Ambient Occlusion - AO).
        :param p: Точка на поверхности.
        :param n: Нормаль поверхности в точке p.
        :return: Коэффициент AO (от 0.0 до 1.0), где 0.0 - полная окклюзия, 1.0 - нет окклюзии.
        """
        ao = 0.0

        del_ = 0.01
        for i in range(5):
            d_p = del_ + del_ * 0.5 * ti.cast(i, ti.f32)
            ao_step = self.dist(p + n * d_p)
            ao += tm.max(0.0, d_p - ao_step) * 0.5
        return 1.0 - tm.clamp(ao, 0.0, 1.0)


    @ti.func
    def ray_march(self, ro: tm.vec3, rd: tm.vec3):
        """
        Основной алгоритм трассировки лучей
        :param ro: Начало луча
        :param rd: Направление луча
        :return: Кортеж (общее_пройденное_расстояние, конечная_точка, индекс_материала).
        """
        p = tm.vec3(0.0)
        d = 0.0
        idx = self.materials.shape[0] - 1
        for i in range(self.max_steps):
            p = ro + d * rd
            ds, current_idx = self.dist_and_idx(p)
            d += ds
            idx = current_idx
            if abs(ds) < self.eps or d > self.max_dist:
                break
        return d, p, idx

    @ti.func
    def shadow(self, ro: tm.vec3, lp: tm.vec3, n: tm.vec3):
        """
        Расчет жестких теней.
        :param ro: Точка на поверхности объекта.
        :param lp: Позиция источника света.
        :param n: Нормаль поверхности в точке ro.
        :return: Коэффициент тени (0.0 - в тени, 1.0 - освещен).
        """
        ld = lp - ro
        d_max = tm.length(ld)
        rd = tm.normalize(ld)

        ro_offset = ro + n * self.eps * 2.0

        d = 0.0
        res = 1.0
        for i in range(self.max_steps):
            current_p = ro_offset + d * rd
            ds = self.dist(current_p)
            d += ds


            if d > d_max:
                break
            if ds < self.eps:
                res = 0.0
                break
        return res

    @ti.func
    def cast_ray(self, ro: tm.vec3, rd: tm.vec3):
        """
        Выполняет трассировку луча и вычисляет итоговый цвет пикселя,
        включая цвет объекта, освещение, тени и AO.
        :param ro: Начало луча.
        :param rd: Направление луча.
        :return: Кортеж
        """
        d, p, idx = self.ray_march(ro, rd)
        background_color = self.materials[self.materials.shape[0] - 1]

        mate_color = background_color

        if idx == 1:
            t = self.t[0]
            mate_color = texture(p.xz, t)
        else:
            if idx < self.materials.shape[0] -1:
                mate_color = self.materials[idx]
            else:
                mate_color = background_color

        lp = tm.vec3(2.0, 5.0, 5.0)

        col = black
        n = tm.vec3(0.0)

        if d < self.max_dist:
            n = self.normal(p)

            ld = tm.normalize(lp - p)
            lamb, spec = blinn_phong(n, rd, ld, 32)
            shd = self.shadow(p, lp, n)
            ao = self.ambient_occlusion(p, n)

            amb = 0.1 * mate_color * ao
            dif = mate_color * lamb * ao
            spe = white * spec * shd

            col = amb + (dif + spe) * shd
        else:
            col = background_color - abs(0.7 * rd.y)  # Фон с градиентом

        return col, d, p, idx, n

    @ti.func
    def multi_cast_ray(self, ro: tm.vec3, rd: tm.vec3):
        """
        Выполняет многократную трассировку лучей для реализации отражений.
        :param ro: Начало луча.
        :param rd: Направление луча.
        :return: Итоговый цвет пикселя с учетом отражений.
        """
        # Первый луч
        col1, d1, p1, idx1, n1 = self.cast_ray(ro, rd)

        col = col1
        is_mirror_object = (idx1 == 0) or (idx1 == 2)

        if d1 < self.max_dist and is_mirror_object:
            ro2 = p1 + n1 * self.eps * 2.0
            rd2 = tm.reflect(rd, n1)
            col2, d2, p2, idx2, n2 = self.cast_ray(ro2, rd2)
            reflection_strength = 0.7
            if d2 < self.max_dist:
                col = tm.mix(col1, col2, reflection_strength)
            else:

                col = tm.mix(col1, col2, reflection_strength * tm.exp(-d2 * 0.05))

        fog_strength = tm.smoothstep(10.0, 50.0, d1)
        col = tm.mix(col, self.materials[self.materials.shape[0] - 1], fog_strength)

        return col

    @ti.func
    def main_image(self, uv: tm.vec2, t: ti.f32, cursor: tm.vec2) -> tm.vec3:
        """
        Главная функция шейдера, которая вызывается для каждого пикселя.
        Управляет камерой и запускает трассировку лучей.
        :param uv: Нормализованные 2D-координаты пикселя (-1 до 1).
        :param t: Текущее время.
        :param cursor: Позиция курсора мыши (для управления камерой).
        :return: Итоговый цвет пикселя.
        """
        self.t[0] = t


        camera_rot_y = cursor.x * 2 * tm.pi
        m_rot = rot_y(camera_rot_y)
        camera_pitch = cursor.y * 0.5 * tm.pi - 0.2
        camera_base_pos = tm.vec3(0.0, 1.0, -5.0)
        camera_side_offset = tm.vec3(ti.sin(t * 0.3) * 0.8, 0.0, 0.0)
        ro = m_rot @ (camera_base_pos + camera_side_offset)
        uv_rotated_pitch = tm.vec2(uv.x, uv.y * tm.cos(camera_pitch) - 1.0 * tm.sin(camera_pitch))
        rd = m_rot @ tm.normalize(tm.vec3(uv_rotated_pitch.x, uv_rotated_pitch.y, 1.0))
        col = self.multi_cast_ray(ro, rd)
        return col


if __name__ == "__main__":
    ti.init(arch=ti.opengl)
    shader = RayMarchingShader("RayMarching Shader with SDFs and Effects", res=(1280, 720))
    shader.main_loop()