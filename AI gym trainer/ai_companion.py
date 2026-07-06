"""
ai_companion.py
Rule-based AI fitness companion.
Answers workout questions, gives encouragement, and coaches the user.
No external API needed — works fully offline.
"""
import re
import random

# ── Response banks ────────────────────────────────────────────────────────────
GREETINGS = [
    "Hey {name}! Ready to crush it today?",
    "Hi {name}! Let's get moving!",
    "Hello {name}! Great to see you here!",
]

ENCOURAGEMENT = [
    "You're doing amazing, {name}! Keep pushing!",
    "Great work! Don't stop now!",
    "You've got this, {name}! Stay strong!",
    "Incredible effort! Keep it up!",
    "That's the spirit! Push through!",
]

TIRED_RESPONSES = [
    "I know it's tough, {name}, but you're almost there! Take a breath and keep going.",
    "Feeling tired is normal — it means you're working hard! Slow down if needed but don't quit.",
    "Your body is stronger than your mind thinks. You can do this!",
]

REST_ADVICE = {
    "push_up":        "Rest 60–90 seconds between push-up sets.",
    "squat":          "Rest 90 seconds between squat sets for best recovery.",
    "bicep_curl":     "Rest 45–60 seconds between curl sets.",
    "lunge":          "Rest 60 seconds between lunge sets.",
    "shoulder_press": "Rest 90 seconds between shoulder press sets.",
    "jumping_jack":   "Jumping jacks are cardio — rest 30 seconds between sets.",
    "plank":          "Rest 30–60 seconds between plank holds.",
    "sit_up":         "Rest 45 seconds between sit-up sets.",
    "leg_raise":      "Rest 45 seconds between leg raise sets.",
    "tricep_dip":     "Rest 60 seconds between tricep dip sets.",
}

FORM_TIPS = {
    "push_up":        "Keep your core tight, back flat, and elbows at 45 degrees from your body.",
    "squat":          "Feet shoulder-width apart, chest up, knees tracking over toes, sit back into it.",
    "bicep_curl":     "Keep your elbows pinned to your sides and fully extend at the bottom.",
    "lunge":          "Step forward, lower your back knee toward the floor, keep your torso upright.",
    "shoulder_press": "Press directly overhead, don't arch your lower back, control the descent.",
    "jumping_jack":   "Land softly, keep a slight bend in your knees, arms fully extended overhead.",
    "plank":          "Straight line from head to heels, squeeze your glutes and core, breathe steadily.",
    "sit_up":         "Feet flat, hands behind head lightly, curl up using your abs not your neck.",
    "leg_raise":      "Keep your lower back pressed to the floor, legs straight, lower slowly.",
    "tricep_dip":     "Hands shoulder-width, elbows pointing back, lower until arms are at 90 degrees.",
}

CALORIE_INFO = {
    "push_up":        "Push-ups burn roughly 7–10 calories per minute.",
    "squat":          "Squats burn about 5–8 calories per minute.",
    "bicep_curl":     "Bicep curls burn around 3–5 calories per minute.",
    "lunge":          "Lunges burn approximately 5–8 calories per minute.",
    "shoulder_press": "Shoulder press burns about 6–9 calories per minute.",
    "jumping_jack":   "Jumping jacks burn 8–12 calories per minute — great cardio!",
    "plank":          "Planks burn 3–5 calories per minute but build serious core strength.",
    "sit_up":         "Sit-ups burn about 4–6 calories per minute.",
    "leg_raise":      "Leg raises burn 4–6 calories per minute.",
    "tricep_dip":     "Tricep dips burn about 5–8 calories per minute.",
}

MUSCLE_INFO = {
    "push_up":        "Push-ups work your chest, triceps, shoulders, and core.",
    "squat":          "Squats target your quads, hamstrings, glutes, and core.",
    "bicep_curl":     "Bicep curls isolate your biceps and forearms.",
    "lunge":          "Lunges work your quads, glutes, hamstrings, and improve balance.",
    "shoulder_press": "Shoulder press targets your deltoids, triceps, and upper traps.",
    "jumping_jack":   "Jumping jacks work your whole body — great for cardio and coordination.",
    "plank":          "Planks strengthen your entire core, shoulders, and back.",
    "sit_up":         "Sit-ups target your rectus abdominis and hip flexors.",
    "leg_raise":      "Leg raises work your lower abs and hip flexors.",
    "tricep_dip":     "Tricep dips target your triceps, chest, and front deltoids.",
}

GOAL_ADVICE = {
    "weight_loss":    "For weight loss, keep rest short (30–45s) and add cardio between sets.",
    "muscle_gain":    "For muscle gain, use heavier resistance, rest 90s, and eat enough protein.",
    "general_fitness":"For general fitness, mix strength and cardio, stay consistent, and sleep well.",
}

UNKNOWN_RESPONSES = [
    "That's a great question! I'm focused on your workout right now. Ask me about form, rest, or muscles!",
    "I'm your fitness coach — ask me about your exercise form, rest times, or calories burned!",
    "I'm not sure about that, but I can help with your workout! Try asking about form or rest.",
]


# ── Intent matching ───────────────────────────────────────────────────────────
def _match(text: str, keywords: list) -> bool:
    t = text.lower()
    return any(k in t for k in keywords)


def get_reply(message: str, name: str, exercise: str, goal: str,
              reps: int, target: int) -> str:
    """
    Generate a contextual reply to the user's message.
    Fully offline — no API calls.
    """
    msg = message.strip().lower()
    ex  = exercise.replace("_", " ")

    # Greeting
    if _match(msg, ["hello", "hi", "hey", "sup", "what's up", "howdy"]):
        return random.choice(GREETINGS).format(name=name)

    # How many reps / progress
    if _match(msg, ["how many", "reps", "count", "progress", "done"]):
        left = max(0, target - reps)
        if reps == 0:
            return f"You haven't started yet, {name}! Get into position and begin your {ex}."
        if left == 0:
            return f"You've completed all {target} reps! Amazing work, {name}!"
        return f"You've done {reps} out of {target} reps. Just {left} more to go, {name}!"

    # Tired / pain
    if _match(msg, ["tired", "exhausted", "can't", "cannot", "hurts", "pain", "hard", "difficult"]):
        return random.choice(TIRED_RESPONSES).format(name=name)

    # Encouragement
    if _match(msg, ["motivate", "encourage", "push", "help me", "come on", "let's go"]):
        return random.choice(ENCOURAGEMENT).format(name=name)

    # Form / technique
    if _match(msg, ["form", "technique", "how to", "correct", "proper", "posture", "tips"]):
        return FORM_TIPS.get(exercise, f"Focus on controlled movement and full range of motion for {ex}.")

    # Rest time
    if _match(msg, ["rest", "break", "pause", "wait", "recover", "recovery"]):
        return REST_ADVICE.get(exercise, "Rest 60–90 seconds between sets.")

    # Calories
    if _match(msg, ["calorie", "calories", "burn", "burning", "energy"]):
        return CALORIE_INFO.get(exercise, f"You're burning calories with every rep of {ex}!")

    # Muscles worked
    if _match(msg, ["muscle", "muscles", "work", "target", "body part", "which"]):
        return MUSCLE_INFO.get(exercise, f"The {ex} works multiple muscle groups effectively.")

    # Goal advice
    if _match(msg, ["goal", "weight loss", "muscle gain", "fitness", "advice", "suggest"]):
        return GOAL_ADVICE.get(goal, "Stay consistent and push yourself a little more each session!")

    # What exercise
    if _match(msg, ["what exercise", "which exercise", "doing", "current"]):
        return f"You're currently doing {ex}, {name}. Target: {target} reps."

    # Stop / quit
    if _match(msg, ["stop", "quit", "end", "finish", "done"]):
        return f"You've done {reps} reps so far. Click 'Stop & Save' when you're ready to end the session."

    # Thanks
    if _match(msg, ["thank", "thanks", "great", "awesome", "good job"]):
        return f"You're welcome, {name}! Now let's get back to those {ex}s!"

    # Default
    return random.choice(UNKNOWN_RESPONSES)
