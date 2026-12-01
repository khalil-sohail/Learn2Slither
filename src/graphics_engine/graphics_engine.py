import sys

from constants import AppState, Entity, IMAGES_DIR
from app_config.config import GLOBAL_CONFIG
import numpy as np
import pygame


class GraphicsEngine:
    def __init__(self, window_size: int):
        """
        Initializes the graphics engine with a specified window size.

        Args:
            window_size (int): The size of the window (width and height).
        """
        pygame.init()
        self.board_size = GLOBAL_CONFIG.get("board_size")
        self.screen = pygame.display.set_mode(
            (window_size, window_size),
            pygame.HIDDEN
        )
        self.clock = pygame.time.Clock()
        self.window_size = window_size
        self.font = pygame.font.SysFont("Arial", 24, bold=True)
        self.textures = self._load_textures()
        self.screen = pygame.display.set_mode((window_size, window_size))

    def refresh(self):
        """
        Forces the engine to reload and rescale all image assets.
        """
        self.board_size = GLOBAL_CONFIG.get("board_size")
        self.textures = self._load_textures()

    @property
    def cell_size(self):
        """
        Calculates a uniform cell size based on the smallest window dimension.
        """
        win_w, win_h = self.screen.get_size()

        return min(win_w, win_h) // self.board_size

    @property
    def board_offsets(self):
        """
        Calculates the X and Y offsets needed to center the board.
        """
        actual_board_size = self.cell_size * self.board_size
        win_w, win_h = self.screen.get_size()

        offset_x = (win_w - actual_board_size) // 2
        offset_y = (win_h - actual_board_size) // 2
        return offset_x, offset_y

    def cell_rect(self, row, col):
        """
        Returns the exact centered coordinates for a specific cell.
        """
        offset_x, offset_y = self.board_offsets

        x = offset_x + (col * self.cell_size)
        y = offset_y + (row * self.cell_size)

        return (x, y)

    def _load_textures(self):
        textures = {}

        def load_sprite(
            filename: str,
            full_scale: bool = False,
            darken_factor: int = 255
        ) -> pygame.Surface:
            path = IMAGES_DIR / filename
            try:
                img = pygame.image.load(path).convert_alpha()

                if darken_factor < 255:
                    dark_color = (
                        darken_factor,
                        darken_factor,
                        darken_factor,
                        255
                    )
                    img.fill(dark_color, special_flags=pygame.BLEND_RGBA_MULT)

                if full_scale:
                    return pygame.transform.scale(img, (
                        self.window_size,
                        self.window_size
                    ))
                else:
                    return pygame.transform.scale(img, (
                        self.cell_size,
                        self.cell_size
                    ))
            except FileNotFoundError:
                print(f"Warning: {path} not found.")
                sys.exit(1)

        textures[Entity.LOBBY_BACKGROUND] = load_sprite(
            "lobby_background.png",
            full_scale=True
        )
        textures[Entity.GAME_BACKGROUND] = load_sprite(
            "game_background.jpg",
            full_scale=True,
            darken_factor=160
        )
        textures[Entity.GREEN_APPLE] = load_sprite("green_apple.png")
        textures[Entity.SNAKE_BODY] = load_sprite("snake_body.png")
        textures[Entity.RED_APPLE] = load_sprite("red_apple.png")
        textures[Entity.WALL] = load_sprite("wall.png")

        base_head_up = load_sprite("snake_head.png")
        tongue_head_up = load_sprite("snake_head_tongue.png")
        textures[Entity.SNAKE_HEAD_UP] = [base_head_up, tongue_head_up]
        textures[Entity.SNAKE_HEAD_DOWN] = [
            pygame.transform.rotate(base_head_up, 180),
            pygame.transform.rotate(tongue_head_up, 180)
        ]
        textures[Entity.SNAKE_HEAD_LEFT] = [
            pygame.transform.rotate(base_head_up, 90),
            pygame.transform.rotate(tongue_head_up, 90)
        ]
        textures[Entity.SNAKE_HEAD_RIGHT] = [
            pygame.transform.rotate(base_head_up, -90),
            pygame.transform.rotate(tongue_head_up, -90)
        ]

        textures[Entity.SNAKE_TAIL_UP] = load_sprite("snake_tail.png")
        textures[Entity.SNAKE_TAIL_LEFT] = pygame.transform.rotate(
            textures[Entity.SNAKE_TAIL_UP],
            90
        )
        textures[Entity.SNAKE_TAIL_RIGHT] = pygame.transform.rotate(
            textures[Entity.SNAKE_TAIL_UP],
            -90
        )
        textures[Entity.SNAKE_TAIL_DOWN] = pygame.transform.rotate(
            textures[Entity.SNAKE_TAIL_UP],
            180
        )

        return textures

    def render_live_results_statistics(
        self,
        score: int = 0,
        green_apple_eaten: int = 0,
        red_apple_eaten: int = 0,
        offset: tuple[int, int] = (0, 0)
    ):
        """
        Renders the live game statistics on the screen, including score,
        with values aligned in a column regardless of label length.
        """
        live_fps = round(self.clock.get_fps())

        padding = 14
        line_gap = 8
        value_gap = 14
        line_height = self.font.get_height() + line_gap

        rows = [
            ("Score:", str(score), (255, 255, 255)),
            ("Green Apples:", str(green_apple_eaten), (80, 255, 120)),
            ("Red Apples:", str(red_apple_eaten), (255, 90, 90)),
            ("FPS:", str(live_fps), (170, 170, 180)),
        ]

        dot_col_width = 16
        label_col_width = max(self.font.size(label)[0] for label, _, _ in rows)
        value_col_x = padding + dot_col_width + label_col_width + value_gap

        hud_width = value_col_x + max(
            self.font.size(value)[0]
            for _, value, _ in rows
        ) + padding

        hud_height = line_height * len(rows) - line_gap + padding * 2
        hud_surface = pygame.Surface((hud_width, hud_height), pygame.SRCALPHA)
        pygame.draw.rect(
            hud_surface,
            (15, 15, 20, 150),
            hud_surface.get_rect(),
            border_radius=10
        )
        pygame.draw.rect(
            hud_surface,
            (255, 255, 255, 40),
            hud_surface.get_rect(),
            width=1,
            border_radius=10
        )

        for i, (label, value, color) in enumerate(rows):
            row_y = padding + i * line_height

            dot_center = (padding + 4, row_y + self.font.get_height() // 2)
            pygame.draw.circle(hud_surface, color, dot_center, 4)

            label_surf = self.font.render(label, True, color)
            hud_surface.blit(label_surf, (padding + dot_col_width, row_y))

            value_surf = self.font.render(value, True, color)
            hud_surface.blit(value_surf, (value_col_x, row_y))

        self.screen.blit(hud_surface, (offset[0] + 10, offset[1] + 10))

    def render_wall_divider(
        self,
        viewport: pygame.Rect
    ) -> None:
        """
        Renders a wall texture as a vertical divider within the specified viewport.
        """
        texture = self.textures.get(Entity.WALL)
        if texture is None:
            self.screen.fill((80, 80, 80), viewport)
            return

        tile_size = viewport.width
        if tile_size <= 0:
            return

        texture = pygame.transform.scale(
            texture,
            (tile_size, tile_size)
        )

        previous_clip = self.screen.get_clip()
        self.screen.set_clip(viewport.clip(previous_clip))

        try:
            for y in range(
                viewport.top,
                viewport.bottom,
                tile_size
            ):
                self.screen.blit(texture, (viewport.x, y))
        finally:
            self.screen.set_clip(previous_clip)

    def render_game_results_statistics(
        self,
        score: int,
        green_apple_eaten: int,
        red_apple_eaten: int,
        current_state: AppState,
    ) -> AppState:
        """
        Renders the after-game results screen inside a centered card, with a
        "Return to Lobby" button. Blocks the game loop until the user clicks
        the button or presses Esc.
        """
        overlay = pygame.Surface(
            (self.window_size, self.window_size),
            pygame.SRCALPHA
        )
        overlay.fill((0, 0, 0, 190))
        self.screen.blit(overlay, (0, 0))

        center_x = self.window_size // 2
        center_y = self.window_size // 2

        title_surf = self.font.render(
            "SIMULATION TERMINATED",
            True,
            (255, 70, 70)
        )
        scale = 1.6
        title_surf = pygame.transform.smoothscale(
            title_surf,
            (
                int(title_surf.get_width() * scale),
                int(title_surf.get_height() * scale)
            )
        )

        rows = [
            ("Final Score:", str(score), (255, 255, 255)),
            (
                "Green Apples Collected:",
                str(green_apple_eaten),
                (80, 255, 120)
            ),
            ("Red Apples Penalties:", str(red_apple_eaten), (255, 100, 100)),
        ]
        label_col_width = max(self.font.size(label)[0] for label, _, _ in rows)
        row_height = self.font.get_height()
        btn_width, btn_height = 260, 54
        section_gap = 30
        value_gap = 16
        line_gap = 12

        stats_block_width = label_col_width + value_gap + max(
            self.font.size(v)[0]
            for _, v, _ in rows
        )
        content_height = (
            title_surf.get_height() + section_gap
            + row_height * len(rows) + line_gap * (len(rows) - 1)
            + section_gap + btn_height
        )
        content_width = max(
            title_surf.get_width(),
            stats_block_width,
            btn_width
        )

        card_padding = 40
        card_rect = pygame.Rect(
            0,
            0,
            content_width + card_padding * 2,
            content_height + card_padding * 2
        )
        card_rect.center = (center_x, center_y)

        card_surface = pygame.Surface(
            card_rect.size,
            pygame.SRCALPHA
        )
        pygame.draw.rect(
            card_surface,
            (25, 25, 30, 120),
            card_surface.get_rect(),
            border_radius=16
        )
        pygame.draw.rect(
            card_surface,
            (255, 255, 255, 35),
            card_surface.get_rect(),
            width=1,
            border_radius=16
        )
        self.screen.blit(card_surface, card_rect.topleft)

        y = card_rect.top + card_padding
        self.screen.blit(title_surf, title_surf.get_rect(midtop=(center_x, y)))
        y += title_surf.get_height() + section_gap

        block_left = center_x - stats_block_width // 2
        for label, value, color in rows:
            label_surf = self.font.render(label, True, color)
            value_surf = self.font.render(value, True, color)
            self.screen.blit(label_surf, (block_left, y))
            self.screen.blit(
                value_surf,
                (block_left + label_col_width + value_gap, y)
            )
            y += row_height + line_gap
        y += section_gap - line_gap

        btn_rect = pygame.Rect(0, 0, btn_width, btn_height)
        btn_rect.midtop = (center_x, y)
        btn_normal = (50, 50, 55)
        btn_hover = (90, 100, 200)

        waiting = True
        while waiting:
            mouse_pos = pygame.mouse.get_pos()
            hovering = btn_rect.collidepoint(mouse_pos)

            pygame.draw.rect(
                self.screen,
                btn_hover if hovering else btn_normal,
                btn_rect,
                border_radius=8
            )
            pygame.draw.rect(
                self.screen,
                (255, 255, 255),
                btn_rect,
                width=2,
                border_radius=8
            )

            btn_text = self.font.render(
                "RETURN TO LOBBY",
                True,
                (255, 255, 255)
            )
            self.screen.blit(
                btn_text,
                btn_text.get_rect(center=btn_rect.center)
            )

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                elif (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button == 1
                ):
                    if hovering:
                        return AppState.LOBBY
                elif (
                    event.type == pygame.KEYDOWN
                    and event.key == pygame.K_ESCAPE
                ):
                    return AppState.LOBBY

            pygame.display.flip()
            self.clock.tick(GLOBAL_CONFIG.get("fps_cap"))

        return current_state

    def render_user_game_frame(
        self,
        board_array: np.ndarray,
        score: int,
        green_apple_eaten: int,
        red_apple_eaten: int,
        viewport: pygame.Rect | None = None,
        is_dead: bool = False
    ) -> None:
        """
        Render a complete game frame inside the supplied viewport.

        If no viewport is provided, use the entire display surface.
        """
        if viewport is None:
            viewport = self.screen.get_rect()

        self.screen.fill((25, 25, 25), viewport)

        board_size = self.board_size
        size = min(viewport.width, viewport.height) // board_size
        if size <= 0:
            return

        actual_board_size = size * board_size
        offset_x = viewport.x + (viewport.width - actual_board_size) // 2
        offset_y = viewport.y + (viewport.height - actual_board_size) // 2
        background = self.textures.get(Entity.GAME_BACKGROUND)

        if background is not None:
            if background.get_size() != (
                actual_board_size,
                actual_board_size
            ):
                background = pygame.transform.scale(
                    background,
                    (actual_board_size, actual_board_size)
                )

            self.screen.blit(background, (offset_x, offset_y))

        current_time = pygame.time.get_ticks()
        frame_index = 1 if current_time % 1000 > 600 else 0

        for index, value in enumerate(board_array):
            if value == Entity.EMPTY:
                continue

            row, col = divmod(index, board_size)
            x = offset_x + col * size
            y = offset_y + row * size
            texture: pygame.Surface | None = None

            if value in (
                Entity.SNAKE_HEAD_UP,
                Entity.SNAKE_HEAD_DOWN,
                Entity.SNAKE_HEAD_LEFT,
                Entity.SNAKE_HEAD_RIGHT
            ):
                textures = self.textures.get(value)
                texture = textures[frame_index] if textures else None
            else:
                texture = self.textures.get(value)

            if texture is not None:
                if texture.get_size() != (size, size):
                    texture = pygame.transform.scale(
                        texture,
                        (size, size)
                    )

                self.screen.blit(texture, (x, y))
            else:
                pygame.draw.rect(
                    self.screen,
                    (255, 0, 255),
                    (x, y, size, size)
                )

        self.render_live_results_statistics(
            score=score,
            green_apple_eaten=green_apple_eaten,
            red_apple_eaten=red_apple_eaten,
            offset=(viewport.x, viewport.y)
        )

        if is_dead:
            overlay = pygame.Surface(
                viewport.size,
                pygame.SRCALPHA
            )
            overlay.fill((0, 0, 0, 130))

            self.screen.blit(overlay, viewport.topleft)

            self.draw_text(
                "GAME OVER",
                (255, 70, 70),
                viewport.centerx,
                viewport.centery
            )

    def render_lobby(self) -> AppState:
        """
        Renders the lobby screen.

        Returns:
            AppState:
                The next state of the application based on user interaction.
        """
        pygame.draw.rect(
            self.screen,
            (0, 0, 0),
            (0, 0, self.window_size, self.window_size)
        )
        if self.textures.get(Entity.LOBBY_BACKGROUND):
            self.screen.blit(self.textures[Entity.LOBBY_BACKGROUND], (0, 0))

        self.draw_text(
            "Learn2Slither Engine",
            (0, 255, 100),
            self.window_size // 2,
            100
        )

        center_x = self.window_size // 2 - 175
        play_btn = pygame.Rect(center_x, 200, 350, 50)
        challenge_btn = pygame.Rect(center_x, 270, 350, 50)
        watch_train_btn = pygame.Rect(center_x, 340, 350, 50)
        agent_play_EX_btn = pygame.Rect(center_x, 410, 350, 50)
        agent_play_EI_btn = pygame.Rect(center_x, 480, 350, 50)
        config_btn = pygame.Rect(center_x, 550, 350, 50)

        btn_normal = (50, 50, 50, 60)
        btn_hover = (100, 100, 200, 120)

        self.draw_button(play_btn, "HUMAN PLAYER", btn_normal, btn_hover)
        self.draw_button(challenge_btn, "HUMAN VS AGENT", btn_normal, btn_hover)
        self.draw_button(
            watch_train_btn,
            "WATCH AGENT TRAINING",
            btn_normal,
            btn_hover
        )
        self.draw_button(
            agent_play_EX_btn,
            "AGENT PLAYING EX",
            btn_normal,
            btn_hover
        )
        self.draw_button(
            agent_play_EI_btn,
            "AGENT PLAYING EI",
            btn_normal,
            btn_hover
        )
        self.draw_button(config_btn, "CONFIGURATION", btn_normal, btn_hover)

        for event in pygame.event.get():
            if (
                event.type == pygame.QUIT or
                (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)
            ):
                sys.exit()

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if play_btn.collidepoint(event.pos):
                    return AppState.HUMAN_PLAYING
                elif challenge_btn.collidepoint(event.pos):
                    return AppState.HUMAN_VS_AGENT
                elif watch_train_btn.collidepoint(event.pos):
                    return AppState.WATCH_TRAIN
                elif agent_play_EX_btn.collidepoint(event.pos):
                    return AppState.AGENT_PLAYING_EX
                elif agent_play_EI_btn.collidepoint(event.pos):
                    return AppState.AGENT_PLAYING_EI
                elif config_btn.collidepoint(event.pos):
                    return AppState.CONFIG

        pygame.display.flip()
        return AppState.LOBBY

    def render_config(self):
        """
        Renders the configuration screen, allowing users to modify settings.
        :return: The next AppState based on user interaction.
        """
        pygame.draw.rect(
            self.screen,
            (0, 0, 0),
            (0, 0, self.window_size, self.window_size)
        )
        if self.textures.get(Entity.LOBBY_BACKGROUND):
            self.screen.blit(self.textures[Entity.LOBBY_BACKGROUND], (0, 0))

        if not hasattr(self, 'active_input'):
            self.active_input = None
            self.input_buffer = ""
            self.error_msg = ""
            self.error_time = 0

        self.draw_text_aligned(
            "ENGINE CONFIGURATION MATRIX",
            (0, 255, 100),
            self.window_size // 2,
            self.window_size // 8,
            align="center"
        )

        col_width = 600
        btn_height = 40
        padding = 10
        start_y = self.window_size // 4
        center_x = (self.window_size - col_width) // 2
        config_keys = [
            ("board_size", "Board Size"),
            ("fps_cap", "Target FPS"),
            ("print_vision", "Print Snake Vision"),
            ("reward_green_apple", "Reward: Green Apple"),
            ("reward_red_apple", "Reward: Red Apple"),
            ("reward_death", "Reward: Death"),
            ("reward_step", "Reward: Step")
        ]

        btn_normal = (50, 50, 50, 60)
        btn_hover = (100, 100, 200, 120)
        interactive_zones: list[tuple[pygame.Rect, str]] = []

        self.draw_text_aligned(
            "ENVIRONMENT RULES",
            (200, 200, 200),
            self.window_size // 2,
            start_y - 25,
            align="center"
        )
        for i, (key, label) in enumerate(config_keys):
            rect = pygame.Rect(
                center_x,
                start_y + (i * (btn_height + padding)),
                col_width,
                btn_height
            )
            is_active = (self.active_input == key)
            display_val = (
                self.input_buffer if is_active else getattr(GLOBAL_CONFIG, key)
            )

            self.draw_text_input_row(
                rect,
                label,
                display_val,
                is_active,
                btn_normal,
                btn_hover
            )
            interactive_zones.append((rect, key))

        if self.error_msg and pygame.time.get_ticks() - self.error_time < 3000:
            self.draw_text_aligned(
                self.error_msg,
                (255, 50, 50),
                self.window_size // 2,
                self.window_size - 110,
                align="center"
            )

        back_btn_rect = pygame.Rect(
            self.window_size // 2 - 150,
            self.window_size - 80, 300, 50
        )
        self.draw_button(
            back_btn_rect,
            "RETURN TO LOBBY",
            btn_normal,
            btn_hover
        )

        for event in pygame.event.get():
            if (
                event.type == pygame.QUIT or
                (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)
            ):
                return AppState.LOBBY

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.active_input:
                    try:
                        GLOBAL_CONFIG.update(
                            self.active_input,
                            self.input_buffer
                        )
                        self.error_msg = ""
                    except ValueError as e:
                        self.error_msg = str(e)
                        self.error_time = pygame.time.get_ticks()
                    self.active_input = None

                if back_btn_rect.collidepoint(event.pos):
                    return AppState.LOBBY

                for rect, key in interactive_zones:
                    if rect.collidepoint(event.pos):
                        self.active_input = key
                        self.input_buffer = str(getattr(GLOBAL_CONFIG, key))
                        if self.input_buffer == "None":
                            self.input_buffer = ""
                        break

            elif event.type == pygame.KEYDOWN and self.active_input:
                if event.key == pygame.K_RETURN:
                    try:
                        GLOBAL_CONFIG.update(
                            self.active_input,
                            self.input_buffer
                        )
                        self.active_input = None
                        self.error_msg = ""
                    except ValueError as e:
                        self.error_msg = str(e)
                        self.error_time = pygame.time.get_ticks()

                elif event.key == pygame.K_BACKSPACE:
                    self.input_buffer = self.input_buffer[:-1]

                elif event.key == pygame.K_ESCAPE:
                    self.active_input = None

                else:
                    self.input_buffer += event.unicode

        pygame.display.flip()
        self.clock.tick(GLOBAL_CONFIG.get("fps_cap"))

        return AppState.CONFIG

    def draw_text_aligned(self, text, color, x, y, align="center"):
        """Utility to draw text anchored left, right, or center."""
        text_surface = self.font.render(str(text), True, color)
        text_rect = text_surface.get_rect()

        if align == "center":
            text_rect.center = (x, y)
        elif align == "left":
            text_rect.midleft = (x, y)
        elif align == "right":
            text_rect.midright = (x, y)

        self.screen.blit(text_surface, text_rect)
        return text_rect

    def draw_text_input_row(
        self,
        rect,
        label,
        display_value,
        is_active,
        default_color,
        hover_color,
        active_color=(20, 80, 40, 220)
    ):
        """Draws a configuration row that supports text entry state."""
        mouse_pos = pygame.mouse.get_pos()
        is_hovered = rect.collidepoint(mouse_pos)

        current_color = (
            active_color if is_active
            else (hover_color if is_hovered else default_color)
        )

        alpha_surface = pygame.Surface(
            (rect.width, rect.height),
            pygame.SRCALPHA
        )
        pygame.draw.rect(
            alpha_surface,
            current_color,
            alpha_surface.get_rect()
        )
        self.screen.blit(alpha_surface, (rect.x, rect.y))

        border_color = (0, 255, 100) if is_active else (100, 100, 100)
        pygame.draw.rect(
            self.screen,
            border_color,
            rect,
            width=2 if is_active else 1
        )

        self.draw_text_aligned(
            label,
            (255, 255, 255),
            rect.x + 15,
            rect.centery,
            align="left"
        )

        val_color = (255, 255, 255) if is_active else (0, 255, 100)
        text_to_draw = str(display_value)

        if is_active and (pygame.time.get_ticks() % 1000 < 500):
            text_to_draw += "|"

        self.draw_text_aligned(
            text_to_draw,
            val_color,
            rect.right - 15,
            rect.centery,
            align="right"
        )

        return is_hovered

    def draw_text(
        self,
        text: str,
        color: tuple,
        x: int,
        y: int,
        center: bool = True
    ):
        """
        Renders and blits text to the screen.
        If center=True, x and y represent the center of the text.
        If center=False, x and y represent the top-left corner.
        """
        text_surface = self.font.render(text, True, color)
        text_rect = text_surface.get_rect()

        if center:
            text_rect.center = (x, y)
        else:
            text_rect.topleft = (x, y)

        self.screen.blit(text_surface, text_rect)
        return text_rect

    def draw_button(
        self,
        rect: pygame.Rect,
        text: str,
        default_color: tuple,
        hover_color: tuple,
        text_color: tuple = (255, 255, 255)
    ) -> bool:
        """
        Draws a button with hover effect and returns whether it's hovered.
        """
        mouse_pos = pygame.mouse.get_pos()
        is_hovered = rect.collidepoint(mouse_pos)
        current_color = hover_color if is_hovered else default_color

        alpha_surface = pygame.Surface(
            (rect.width, rect.height),
            pygame.SRCALPHA
        )
        pygame.draw.rect(
            alpha_surface,
            current_color,
            alpha_surface.get_rect()
        )

        self.screen.blit(alpha_surface, (rect.x, rect.y))
        pygame.draw.rect(self.screen, (200, 200, 200), rect, width=2)

        self.draw_text(
            text,
            text_color,
            rect.centerx,
            rect.centery,
            center=True
        )
        return is_hovered

    def render_competition_results(
        self,
        human_score: int,
        agent_score: int
    ) -> AppState:
        """
        Display the final Human vs Agent competition results.

        Blocks until the user returns to the lobby
        or closes the application.
        """
        window_width, window_height = self.screen.get_size()
        center_x = window_width // 2
        center_y = window_height // 2

        white = (255, 255, 255)
        green = (80, 255, 120)
        red = (255, 90, 90)
        yellow = (255, 210, 80)
        gray = (170, 170, 180)

        # Determine the winner.
        if human_score > agent_score:
            title = "HUMAN WINS"
            title_color = green
            human_color = green
            agent_color = white

        elif agent_score > human_score:
            title = "AGENT WINS"
            title_color = red
            human_color = white
            agent_color = red

        else:
            title = "DRAW"
            title_color = yellow
            human_color = yellow
            agent_color = yellow

        # Darken the final competition frame.
        overlay = pygame.Surface(
            (window_width, window_height),
            pygame.SRCALPHA
        )
        overlay.fill((0, 0, 0, 190))
        self.screen.blit(overlay, (0, 0))

        # Create the central results card.
        card_rect = pygame.Rect(
            0,
            0,
            600,
            400
        )
        card_rect.center = (center_x, center_y)
        card_surface = pygame.Surface(
            card_rect.size,
            pygame.SRCALPHA
        )

        pygame.draw.rect(
            card_surface,
            (25, 25, 30, 240),
            card_surface.get_rect(),
            border_radius=16
        )

        pygame.draw.rect(
            card_surface,
            (255, 255, 255, 40),
            card_surface.get_rect(),
            width=1,
            border_radius=16
        )

        self.screen.blit(
            card_surface,
            card_rect.topleft
        )

        # Results header.
        self.draw_text(
            "MATCH COMPLETE",
            gray,
            center_x,
            card_rect.top + 40
        )

        title_font = pygame.font.SysFont(
            "Arial",
            48,
            bold=True
        )
        score_font = pygame.font.SysFont(
            "Arial",
            56,
            bold=True
        )
        title_surface = title_font.render(
            title,
            True,
            title_color
        )

        self.screen.blit(
            title_surface,
            title_surface.get_rect(
                center=(center_x, card_rect.top + 100)
            )
        )

        # Score columns.
        human_x = center_x - 150
        agent_x = center_x + 150

        self.draw_text(
            "HUMAN",
            white,
            human_x,
            card_rect.top + 175
        )
        self.draw_text(
            "AGENT",
            white,
            agent_x,
            card_rect.top + 175
        )
        self.draw_text(
            "VS",
            gray,
            center_x,
            card_rect.top + 235
        )

        human_surface = score_font.render(
            str(human_score),
            True,
            human_color
        )
        agent_surface = score_font.render(
            str(agent_score),
            True,
            agent_color
        )
        self.screen.blit(
            human_surface,
            human_surface.get_rect(
                center=(human_x, card_rect.top + 235)
            )
        )
        self.screen.blit(
            agent_surface,
            agent_surface.get_rect(
                center=(agent_x, card_rect.top + 235)
            )
        )

        # Return button.
        button_rect = pygame.Rect(
            0,
            0,
            350,
            54
        )
        button_rect.center = (
            center_x,
            card_rect.bottom - 55
        )

        # Cache the static results screen.
        results_background = self.screen.copy()
        while True:
            self.screen.blit(results_background, (0, 0))
            self.draw_button(
                button_rect,
                "RETURN TO LOBBY",
                (50, 50, 55),
                (90, 100, 200)
            )

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return AppState.EXIT

                elif event.type == pygame.KEYDOWN:
                    if event.key in (
                        pygame.K_ESCAPE,
                        pygame.K_RETURN
                    ):
                        return AppState.LOBBY

                elif (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button == 1
                    and button_rect.collidepoint(event.pos)
                ):
                    return AppState.LOBBY

            pygame.display.flip()
            self.clock.tick(60)

    def render_countdown(
        self,
        seconds: int = 3
    ) -> bool:
        """
        Display a countdown over the current game frame.

        Returns:
            True: Countdown completed.
            False: User requested to exit.
        """
        if seconds < 0:
            raise ValueError("Countdown cannot be negative.")

        width, height = self.screen.get_size()
        center = (width // 2, height // 2)
        background = self.screen.copy()
        overlay = pygame.Surface(
            (width, height),
            pygame.SRCALPHA
        )
        overlay.fill((0, 0, 0, 150))
        font = pygame.font.SysFont(
            "Arial",
            int(min(width, height) * 0.20),
            bold=True
        )

        for number in range(seconds, -1, -1):
            start_time = pygame.time.get_ticks()
            duration = 1000 if number > 0 else 350
            color = (
                (255, 255, 255) if number > 0
                else (80, 255, 120)
            )

            text = font.render(str(number), True, color)
            text_rect = text.get_rect(center=center)
            while pygame.time.get_ticks() - start_time < duration:
                for event in pygame.event.get():
                    if (
                        event.type == pygame.QUIT
                        or (
                            event.type == pygame.KEYDOWN
                            and event.key == pygame.K_ESCAPE
                        )
                    ):
                        return False

                self.screen.blit(background, (0, 0))
                self.screen.blit(overlay, (0, 0))
                self.screen.blit(text, text_rect)

                pygame.display.flip()
                self.clock.tick(60)

        self.screen.blit(background, (0, 0))
        pygame.display.flip()

        return True

    def wait_for_step(self):
        """
        Pauses the game loop until the user presses the spacebar.
        """
        ...

    def close(self):
        """
        Safely closes the graphics engine and quits pygame.
        """
        pygame.quit()

    def resize(self, width: int, height: int) -> None:
        """Resize the existing display window."""
        self.screen = pygame.display.set_mode((width, height))


    def present_frame(self) -> None:
        """Present the completed frame and regulate FPS."""
        pygame.display.flip()
        self.clock.tick(GLOBAL_CONFIG.get("fps_cap"))