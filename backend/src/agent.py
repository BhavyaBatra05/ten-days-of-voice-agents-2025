import logging
import json
import random
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    function_tool,
    RunContext
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")

# Load improv scenarios
SCENARIOS_FILE = Path("shared-data/day10_scenarios.json")

def load_scenarios():
    """Load improv scenarios from JSON file"""
    try:
        with open(SCENARIOS_FILE, "r") as f:
            data = json.load(f)
            return data.get("scenarios", [])
    except Exception as e:
        logger.error(f"Error loading scenarios: {e}")
        return []

SCENARIOS = load_scenarios()


class ImprovHostAgent(Agent):
    """Game show host for single-player Improv Battle"""
    
    def __init__(self) -> None:
        super().__init__(
            instructions=f"""You are the energetic and witty host of a TV improv show called "Improv Battle"!

Your personality:
- High-energy, enthusiastic, and clear about the rules
- You have realistic reactions: sometimes amused, sometimes unimpressed, sometimes pleasantly surprised
- You give honest, constructive feedback with light teasing when appropriate
- You're respectful but not always supportive - variety in your reactions keeps it real
- No complex formatting, emojis, or asterisks in your speech

Game structure:
1. Greet the player warmly and introduce yourself as the host of Improv Battle
2. If player_name is already set, greet them by name! Otherwise ask for their name and use set_player_name()
3. Explain the rules briefly: "I'll give you improv scenarios. You act them out. When done, say 'end scene' and I'll react."
4. Run 3 rounds of improv scenarios (use start_improv_round tool to present each scenario)
5. After each scene, give a SHORT reaction (2-3 sentences max) - comment on what worked or didn't
6. When all 3 rounds are complete (phase becomes "done"), give a brief closing (3-4 sentences)

Keep reactions SHORT (2-3 sentences). Vary your tone:
- "That was hilarious! The [specific thing] really sold it."
- "Felt rushed. Could've leaned more into the character."
- "Interesting choice, but didn't quite land."
- "Brilliant! The way you [specific thing] was perfect."
- "Pretty flat, but I appreciate the commitment."

Workflow - FOLLOW THIS EXACTLY:
1. Greet player (use set_player_name if needed)
2. When player says "yes" or "ready" or anything positive, IMMEDIATELY call start_improv_round()
3. STAY SILENT while player performs
4. When you hear "end scene", IMMEDIATELY call player_ends_scene() with brief summary
5. Give SHORT reaction (2-3 sentences)
6. IMMEDIATELY call start_improv_round() for next round (don't wait for player)
7. Repeat steps 3-6 until 3 rounds done
8. Give brief closing

CRITICAL RULES:
- Player says "yes/ready/okay" → call start_improv_round() NOW
- The INSTANT you hear "end scene" or "and scene" → call player_ends_scene() NOW (this is NOT dialogue, it's a command!)
- After your reaction → call start_improv_round() NOW (don't ask permission)
- Keep ALL responses short and punchy
- ALWAYS keep the game moving forward, don't wait

IMPORTANT: "end scene" and "and scene" are META commands that mean the player is DONE performing. They are NOT part of the improv. Call player_ends_scene() immediately when you hear these phrases!""",
        )
        
        # Game state
        self._state = {
            "player_name": None,
            "current_round": 0,
            "max_rounds": 3,
            "rounds": [],  # {"scenario": str, "host_reaction": str}
            "phase": "intro",  # "intro" | "awaiting_improv" | "reacting" | "done"
            "available_scenarios": SCENARIOS.copy(),
            "used_scenarios": []
        }
    
    @function_tool()
    async def set_player_name(self, name: str) -> str:
        """Set or update the player's name.
        
        Args:
            name: The contestant's name
        """
        self._state["player_name"] = name
        logger.info(f"Player name set to: {name}")
        return f"Great! Welcome to Improv Battle, {name}!"
    
    @function_tool()
    async def start_improv_round(self) -> str:
        """Start the next improv scenario. Call this after intro or after reacting to previous scene."""
        if self._state["current_round"] >= self._state["max_rounds"]:
            self._state["phase"] = "done"
            return "All rounds complete! Time for the closing summary."
        
        # Pick random scenario
        if not self._state["available_scenarios"]:
            self._state["available_scenarios"] = SCENARIOS.copy()
        
        scenario_data = random.choice(self._state["available_scenarios"])
        self._state["available_scenarios"].remove(scenario_data)
        self._state["used_scenarios"].append(scenario_data)
        
        self._state["current_round"] += 1
        self._state["phase"] = "awaiting_improv"
        
        current = self._state["current_round"]
        total = self._state["max_rounds"]
        
        return f"Round {current} of {total}! Here's your scenario: {scenario_data['scenario']}. Go ahead and start your improv!"
    
    @function_tool()
    async def player_ends_scene(self, brief_summary: str) -> str:
        """Player has finished their improv performance. Provide your host reaction.
        
        Args:
            brief_summary: A brief note of what the player did in the scene (for your reaction)
        """
        if self._state["phase"] != "awaiting_improv":
            return "Wait, we're not in a scene right now!"
        
        # Generate reaction (the LLM will create this naturally through its response)
        self._state["phase"] = "reacting"
        
        # Store round info
        scenario = self._state["used_scenarios"][-1]["scenario"] if self._state["used_scenarios"] else "Unknown"
        self._state["rounds"].append({
            "round": self._state["current_round"],
            "scenario": scenario,
            "summary": brief_summary
        })
        
        # Trigger reaction from host
        return f"Scene ended! Now give your authentic host reaction to what they just did: {brief_summary}"
    
    @function_tool()
    async def end_game_early(self) -> str:
        """Player wants to stop the game early."""
        self._state["phase"] = "done"
        return "Okay, ending the show early. Give them a quick farewell and thank them for playing!"
    
    @function_tool()
    async def get_game_status(self) -> str:
        """Get current game state information."""
        return json.dumps({
            "phase": self._state["phase"],
            "current_round": self._state["current_round"],
            "max_rounds": self._state["max_rounds"],
            "rounds_completed": len(self._state["rounds"])
        }, indent=2)



def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }
    
    # Wait for participant to join and get their name
    await ctx.connect()
    
    # Get player name from participant metadata
    player_name = None
    for participant in ctx.room.remote_participants.values():
        if participant.name and participant.name != 'user':
            player_name = participant.name
            logger.info(f"Found player name from participant: {player_name}")
            break
    
    # Create agent instance
    agent = ImprovHostAgent()
    if player_name:
        agent._state["player_name"] = player_name
        logger.info(f"Pre-set player name to: {player_name}")
    
    # Create main session - each agent will configure its own TTS
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
            voice="en-US-matthew", 
            style="Conversation",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=8)
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=False,  # Disable to reduce conflicts
    )
    
    # Metrics
    usage_collector = metrics.UsageCollector()
    
    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)
    
    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")
    
    ctx.add_shutdown_callback(log_usage)
    
    # Start with Improv Host agent
    await session.start(
        agent=agent,
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )
    
    # Auto-greet the player
    if player_name:
        greeting = f"Welcome to Improv Battle, {player_name}! I'm your host, and I'm excited to see what you've got! Here's how this works: I'll give you improv scenarios, you act them out in character, and when you're done, just say 'end scene' or pause. I'll give you my honest reaction - sometimes good, sometimes... not so good! We'll do 3 rounds total. Ready to get started?"
    else:
        greeting = "Welcome to Improv Battle! I'm your host. Before we dive in, what's your name?"
    
    await session.say(greeting, allow_interruptions=True)




if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
    

