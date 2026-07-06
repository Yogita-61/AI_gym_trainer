class RepCounter:
    def __init__(self):
        self.count = 0
        self.stage = None
        self.exercise_thresholds = {
            'bicep_curl': {'down': 160, 'up': 50},
            'squat': {'up': 160, 'down': 90},
            'pushup': {'up': 160, 'down': 90},
            'lunge': {'up': 160, 'down': 90},
            'jumping_jack': {'down': 0, 'up': 1},
            'shoulder_press': {'down': 90, 'up': 160},
            'plank': {'hold': 170, 'break': 150},
            'sit_up': {'down': 140, 'up': 80},
            'leg_raise': {'down': 160, 'up': 100},
            'tricep_dip': {'up': 160, 'down': 80}
        }
    
    def count_reps(self, angle, exercise_type):
        if exercise_type not in self.exercise_thresholds:
            return self.count
        
        thresholds = self.exercise_thresholds[exercise_type]
        
        if exercise_type == 'jumping_jack':
            if angle == 1 and self.stage == 'down':
                self.stage = 'up'
                self.count += 1
            elif angle == 0:
                self.stage = 'down'
        else:
            if angle > thresholds['down']:
                self.stage = 'down'
            elif angle < thresholds['up'] and self.stage == 'down':
                self.stage = 'up'
                self.count += 1
        
        return self.count
    
    def reset(self):
        self.count = 0
        self.stage = None
