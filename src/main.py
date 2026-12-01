from gymnasium_wrapper import GymnasiumWrapper
from graphics_engine import GraphicsEngine
from general_parsing import parseArguments
from constants import Action, AppState
from utilize import sample_board_size
from app_config import GLOBAL_CONFIG
from dqn_agent import DQNAgent
from pathlib import Path

import numpy as np
import pygame
import sys


def get_input(
    current_action: Action,
    APP_STATE: AppState
) -> tuple[Action, AppState, bool]:
    step_requested = False

    for event in pygame.event.get():
        if (
            event.type == pygame.QUIT or
            (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)
        ):
            return current_action, AppState.EXIT, step_requested

        if (event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE):
            step_requested = True

        if (
            APP_STATE in (
                AppState.HUMAN_PLAYING,
                AppState.HUMAN_VS_AGENT
            ) and event.type == pygame.KEYDOWN
        ):
            if event.key in (pygame.K_UP, pygame.K_w):
                current_action = Action.UP
            elif event.key in (pygame.K_DOWN, pygame.K_s):
                current_action = Action.DOWN
            elif event.key in (pygame.K_LEFT, pygame.K_a):
                current_action = Action.LEFT
            elif event.key in (pygame.K_RIGHT, pygame.K_d):
                current_action = Action.RIGHT

        if (event.type == pygame.KEYDOWN):
            fps = GLOBAL_CONFIG.get("fps_cap")
            new_fps = fps
            if event.key in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_p):
                new_fps = min(fps + 5, 1000)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_m):
                new_fps = max(fps - 5, 0)

            if new_fps != fps:
                GLOBAL_CONFIG.update('fps_cap', new_fps)

    return current_action, APP_STATE, step_requested


def game_loop(
    gfx: GraphicsEngine,
    env: GymnasiumWrapper,
    agent: DQNAgent,
    current_state: AppState
) -> AppState:
    """
    Main game loop for human or agent play.
    Args:
        gfx: GraphicsEngine instance for rendering.
        env: GymnasiumWrapper instance for the Snake environment.
        agent: DQNAgent instance for AI control.
        current_state: Current application state.
    Returns:
        Updated application state after the game loop.
    """
    env.reset(GLOBAL_CONFIG.get("board_size"))
    action: Action = env.board.get_snake_movement_direction()

    while current_state in [
        AppState.HUMAN_PLAYING,
        AppState.WATCH_TRAIN,
        AppState.AGENT_PLAYING_EX,
        AppState.AGENT_PLAYING_EI
    ]:
        action, current_state, step_requested = get_input(
            current_action=action,
            APP_STATE=current_state
        )
        if current_state == AppState.EXIT:
            break

        if GLOBAL_CONFIG.get("fps_cap") == 0 and not step_requested:
            gfx.clock.tick(10)
            continue

        snake_vision = env.board.get_snake_vision_vector(action)
        if current_state == AppState.WATCH_TRAIN:
            action = agent.get_action(snake_vision, explore_mode=True)
        elif current_state in [
            AppState.AGENT_PLAYING_EX,
            AppState.AGENT_PLAYING_EI
        ]:
            action = agent.get_action(
                snake_vision,
                explore_mode=(current_state == AppState.AGENT_PLAYING_EX)
            )

        next_snake_vision, reward, is_dead, _ = env.step(action)
        if current_state == AppState.WATCH_TRAIN:
            agent.remember(
                0,
                snake_vision,
                action,
                next_snake_vision,
                reward,
                is_dead
            )
            agent.train_step(batch_size=GLOBAL_CONFIG.get("batch_size"))

        if current_state in [
            AppState.HUMAN_PLAYING,
            AppState.WATCH_TRAIN,
            AppState.AGENT_PLAYING_EX,
            AppState.AGENT_PLAYING_EI
        ]:
            score, green, red, board = env.board.get_board_statistics()

            gfx.render_user_game_frame(
                board_array=board,
                score=score,
                green_apple_eaten=green,
                red_apple_eaten=red,
                is_dead=is_dead
            )

            gfx.present_frame()

            if is_dead:
                current_state = gfx.render_game_results_statistics(
                    score=score,
                    green_apple_eaten=green,
                    red_apple_eaten=red,
                    current_state=current_state
                )
                break

        snake_vision = next_snake_vision

    return AppState.LOBBY


def human_vs_agent_game_loop(
    gfx: GraphicsEngine,
    human_env: GymnasiumWrapper,
    agent_env: GymnasiumWrapper,
    agent: DQNAgent
) -> AppState:
    """
    Run a competitive Snake game between a human and a DQN agent.

    Both environments must already be initialized with identical
    board states before calling this function.

    Both players:
        - Play on independent boards.
        - Move at the same speed.
        - Follow the same game rules.
        - Continue playing until they die.

    The game ends when both players are dead.
    The player with the highest board score wins.
    """
    if human_env is agent_env:
        raise ValueError("Players must use independent environments.")
    if human_env.board_size != agent_env.board_size:
        raise ValueError("Both players must use the same board size.")

    current_state = AppState.HUMAN_VS_AGENT
    human_action: Action = human_env.board.get_snake_movement_direction()
    human_dead = False
    agent_dead = False
    agent_vision = agent_env.board.get_snake_vision_vector()

    # Configure the competition viewports.
    window_width, window_height = gfx.screen.get_size()
    divider_width = 20
    panel_width = (window_width - divider_width) // 2

    human_viewport = pygame.Rect(
        0,
        0,
        panel_width,
        window_height
    )
    wall_viewport = pygame.Rect(
        panel_width,
        0,
        divider_width,
        window_height
    )
    agent_viewport = pygame.Rect(
        panel_width + divider_width,
        0,
        window_width - panel_width - divider_width,
        window_height
    )

    def render_frame() -> tuple[int, int]:
        """
        Render both players and return their current scores.
        """
        human_score, human_green, human_red, human_board = (
            human_env.board.get_board_statistics()
        )

        agent_score, agent_green, agent_red, agent_board = (
            agent_env.board.get_board_statistics()
        )

        gfx.render_user_game_frame(
            board_array=human_board,
            score=human_score,
            green_apple_eaten=human_green,
            red_apple_eaten=human_red,
            viewport=human_viewport,
            is_dead=human_dead
        )

        gfx.render_user_game_frame(
            board_array=agent_board,
            score=agent_score,
            green_apple_eaten=agent_green,
            red_apple_eaten=agent_red,
            viewport=agent_viewport,
            is_dead=agent_dead
        )

        gfx.render_wall_divider(wall_viewport)
        gfx.present_frame()

        return human_score, agent_score

    # Display the initial state before either player moves.
    human_score, agent_score = render_frame()
    while not (human_dead and agent_dead):
        human_action, current_state, step_requested = get_input(
            current_action=human_action,
            APP_STATE=current_state
        )
        if current_state == AppState.EXIT:
            return AppState.LOBBY

        # Preserve the existing manual step mode.
        if (
            GLOBAL_CONFIG.get("fps_cap") == 0
            and not step_requested
        ):
            gfx.clock.tick(30)
            continue

        # Human movement.
        if not human_dead:
            _, _, human_dead, _ = human_env.step(
                human_action,
                training=False
            )

        # Agent movement.
        if not agent_dead:
            agent_action = agent.get_action(
                agent_vision,
                explore_mode=False
            )

            agent_vision, _, agent_dead, _ = agent_env.step(
                agent_action,
                training=False
            )

        human_score, agent_score = render_frame()

    return gfx.render_competition_results(
        human_score=human_score,
        agent_score=agent_score
    )


def one_session_train(
    env: GymnasiumWrapper,
    agent: DQNAgent,
    board_size: int,
    bucket_index: int,
    balancing_phase: bool = False,
    curriculum_training: bool = False
) -> None:
    """
    Train exactly one Snake episode.

    The caller decides:
        - Which board size to use.
        - Which replay bucket to train.
        - Whether this is a balancing phase.
        - How many episodes to train overall.
        - When checkpoints are saved.

    An episode ends on genuine death or training truncation.
    """
    env.reset(board_size=board_size)
    snake_vision = env.board.get_snake_vision_vector()
    target_update_every = GLOBAL_CONFIG.get("target_update_every")
    train_every = GLOBAL_CONFIG.get("train_every")
    batch_size = GLOBAL_CONFIG.get("batch_size")

    while True:
        agent.env_steps += 1

        action = Action(
            agent.get_action(
                snake_vision,
                explore_mode=True,
                bucket_index=bucket_index
            )
        )

        next_state, reward, is_dead, stop_training = env.step(
            action,
            training=True,
        )
        if stop_training:
            return

        agent.remember(
            bucket_index,
            snake_vision,
            action,
            next_state,
            reward,
            is_dead
        )

        if agent.env_steps % train_every == 0:
            loss = agent.train_step(
                batch_size,
                bucket_index,
                balancing_phase
            )

            if loss is not None:
                if agent.total_steps % target_update_every == 0:
                    agent.update_target_network()

        if is_dead:
            return

        snake_vision = next_state


def train_game_loop(
    env: GymnasiumWrapper,
    eval_env: GymnasiumWrapper,
    agent: DQNAgent
) -> AppState:
    """
    Train using one of two modes:

    Session-based:
        Train N episodes on a fixed 10x10 board.
        Save checkpoints at sessions 1, 10, 100
        (when reached), and at the end.

    Curriculum-based:
        Train using the board-size curriculum until
        sample_board_size() reports completion.
        Save only the final checkpoint.

    Both modes perform one final evaluation.
    """
    training_sessions = GLOBAL_CONFIG.get("training_sessions")
    output_dir = Path(GLOBAL_CONFIG.get("new_weights"))
    save_weights = GLOBAL_CONFIG.get("save_weights")
    agent.session_episodes_completed = 0
    final_path = None

    if save_weights:
        output_dir.mkdir(parents=True, exist_ok=True)

    completed_sessions = 0
    if training_sessions is not None:
        if (not isinstance(training_sessions, int) or training_sessions <= 0):
            raise ValueError(
                "training_sessions must be a positive integer or None."
            )

        bucket_index = 0
        board_size = GLOBAL_CONFIG.get("board_size")

        for session in range(1, training_sessions + 1):
            one_session_train(
                env=env,
                agent=agent,
                board_size=board_size,
                bucket_index=bucket_index,
                balancing_phase=False,
                curriculum_training=False
            )

            agent.last_episode += 1
            completed_sessions += 1
            agent.session_episodes_completed += 1
            if (
                save_weights
                and session in (1, 10, 100)
            ):
                agent.save_model(
                    str(output_dir / f"snake_sessions_{session}.pth")
                )

        if save_weights:
            final_path = output_dir / "snake_sessions_final.pth"

    else:
        while True:
            board_stats = sample_board_size(
                agent.bucket_steps,
                agent.balancing_steps
            )
            if board_stats is None:
                break

            bucket_index, board_size, balancing_phase = board_stats
            one_session_train(
                env=env,
                agent=agent,
                board_size=board_size,
                bucket_index=bucket_index,
                balancing_phase=balancing_phase,
                curriculum_training=True
            )

            agent.last_episode += 1
            completed_sessions += 1
            agent.session_episodes_completed += 1

        if save_weights:
            final_path = output_dir / "snake_curriculum_final.pth"

    if save_weights and final_path is not None:
        agent.save_model(str(final_path))

    print(f"\nTraining completed after {completed_sessions:,} sessions.")
    print(f"Total environment steps: {agent.env_steps:,}")
    print(f"Total optimizer updates: {agent.total_steps:,}")

    if agent.losses:
        recent_losses = agent.losses[-1000:]
        print(
            f"Recent Loss Mean: {np.mean(recent_losses):.6f}, "
            f"Recent Loss Std: {np.std(recent_losses):.6f}"
        )

    print("\nFinal Evaluation:")
    if training_sessions is not None:
        evaluation = agent.evaluate(
            eval_env,
            games_per_board=20,
            force_board_size=10
        )
    else:
        evaluation = agent.evaluate(eval_env, games_per_board=20)
    print(evaluation)

    return AppState.LOBBY


def main(argv):
    try:
        if parseArguments(argv) is False:
            return
    except ValueError as e:
        print(f"Error: {e}")
        return

    pygame.display.init()
    screen_width, screen_height = pygame.display.get_desktop_sizes()[0]
    window_size = int(min(screen_width, screen_height) * 0.85)
    current_state: AppState = AppState[GLOBAL_CONFIG.get("mode")]
    try:
        env = GymnasiumWrapper()
        eval_env = GymnasiumWrapper()
        agent = DQNAgent()
        gfx = None

        if current_state not in [AppState.TRAIN, AppState.EVALUATE]:
            gfx = GraphicsEngine(window_size)

        while current_state != AppState.EXIT:
            if current_state == AppState.TRAIN:
                current_state = train_game_loop(env, eval_env, agent)
                if gfx is None:
                    gfx = GraphicsEngine(window_size)
            elif current_state == AppState.EVALUATE:
                if GLOBAL_CONFIG.get("training_sessions") is not None:
                    print(agent.evaluate(
                        eval_env,
                        games_per_board=GLOBAL_CONFIG.get("evaluate_model"),
                        force_board_size=10
                    ))
                else:
                    print(agent.evaluate(
                        eval_env,
                        games_per_board=GLOBAL_CONFIG.get("evaluate_model")
                    ))
                break
            elif current_state == AppState.HUMAN_VS_AGENT:
                print("Starting Human vs Agent mode...")
                env.reset(GLOBAL_CONFIG.get("board_size"))
                agent_env = env.copy()
                gfx.resize(
                    width=min(2 * window_size + 20, int(screen_width * 0.95)),
                    height=window_size
                )

                try:
                    current_state = human_vs_agent_game_loop(
                        gfx=gfx,
                        human_env=env,
                        agent_env=agent_env,
                        agent=agent
                    )
                finally:
                    if current_state != AppState.EXIT:
                        gfx.resize(
                            width=window_size,
                            height=window_size
                        )
            elif gfx is not None:
                if current_state == AppState.LOBBY:
                    current_state = gfx.render_lobby()
                    if (
                        current_state in [
                            AppState.HUMAN_PLAYING,
                            AppState.HUMAN_VS_AGENT,
                            AppState.WATCH_TRAIN,
                            AppState.AGENT_PLAYING_EX,
                            AppState.AGENT_PLAYING_EI
                        ]
                        and not gfx.render_countdown()
                    ):
                        current_state = AppState.LOBBY
                elif current_state == AppState.CONFIG:
                    current_state = gfx.render_config()
                    if current_state != AppState.CONFIG:
                        gfx.refresh()
                elif current_state in [
                    AppState.HUMAN_PLAYING,
                    AppState.WATCH_TRAIN,
                    AppState.AGENT_PLAYING_EX,
                    AppState.AGENT_PLAYING_EI
                ]:
                    current_state = game_loop(gfx, env, agent, current_state)

    except ValueError as e:
        return print(f"Error: {e}")
    except KeyboardInterrupt:
        return print("\nGame interrupted by user. Exiting...")


if __name__ == "__main__":
    main(sys.argv[1:])
