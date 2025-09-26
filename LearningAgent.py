import pickle, random, math

class Agent:

    def __init__(self):
        self._values = {}
        self._Qvalues = {}

        # Q-learning params
        self._learningRate   = 0.12
        self._discountFactor = 0.96
        self._epsilon        = 0.08
        self._epsilon_min    = 0.01
        self._epsilon_decay  = 0.999

        
        self._v_floor        = 0.45   
        self._clear_front    = 5.0    
        self._clear_side     = 4.0
        self._coast_guard    = 2.0    
        self._danger_front_b = 0.40
        self._danger_front_k = 0.35
        self._very_danger_b  = 0.28   
        self._very_danger_k  = 0.25

       
        self._wall_scrape_hard = 0.18  

        self._last_action = ('straight', 'coast')

    def load(self, filename):
        print('Loading data')
        with open(filename, 'rb') as f:
            self._values  = pickle.load(f)
            self._Qvalues = pickle.load(f)

    def save(self, filename):
        print('Saving data')
        with open(filename, 'wb') as f:
            
            vs = {}
            for (s,a), q in self._Qvalues.items():
                vs[s] = max(vs.get(s, -1e18), q)
            self._values = vs
            pickle.dump(self._values,  f)
            pickle.dump(self._Qvalues, f)

   
    def _finite(self, x, cap=40.0):
        try:
            v = float(x)
            if math.isinf(v) or math.isnan(v): return cap
            return max(0.0, min(v, cap))
        except:
            return cap

    def _danger_front(self, v): return self._danger_front_b + self._danger_front_k*float(v)
    def _very_danger (self, v): return self._very_danger_b  + self._very_danger_k *float(v)

    def _actions_universe(self):
        return [
            ('left','accelerate'), ('left','coast'), ('left','brake'),
            ('straight','accelerate'), ('straight','coast'), ('straight','brake'),
            ('right','accelerate'), ('right','coast'), ('right','brake')
        ]

    def _pick_available(self, desired, possible):
        if desired in possible: return desired
        steer, thr = desired
       
        pref = ['accelerate','coast','brake'] if thr != 'brake' else ['coast','accelerate','brake']
        same = [a for a in possible if a[0]==steer]
        for t in pref:
            for a in same:
                if a[1]==t: return a
        same = [a for a in possible if a[0]=='straight']
        for t in pref:
            for a in same:
                if a[1]==t: return a
        return possible[0]

 
    def getBin(self, obs):
        
        if isinstance(obs, (list, tuple)) and len(obs)==4:
            position, angle, velocity, lidar = obs
        else:
            position = obs.get('position', (0.0,0.0))
            angle    = obs.get('angle', 0.0)
            velocity = obs.get('velocity', 0.0)
            lidar    = obs.get('lidar', [10.0]*5)

        L = [self._finite(d) for d in lidar]
        if len(L) < 5: L = (L + [40.0]*5)[:5]

        pos = (round(float(position[0]),1), round(float(position[1]),1))
        ang = int(round(float(angle)/10.0)*10)
        vel = round(float(velocity),1)
        # 2m lidar bins up to 40m (0..20)
        li  = tuple(int(min(20, max(0, d))//2) for d in L)
        return (pos, ang, vel, li)

   
    def _safety_override(self, velocity, lidar, possibleActions):
        
        l, fl, f, fr, r = [self._finite(x) for x in lidar]
        v = float(velocity)

        
        if v < 0.05 and f >= 0.6:
            return self._pick_available(('straight','accelerate'), possibleActions)
        if v < self._v_floor and f >= self._coast_guard:
            return self._pick_available(('straight','accelerate'), possibleActions)

       
        if min(l, fl, f, fr, r) < self._wall_scrape_hard:
            
            if r <= l:
                return self._pick_available(('left','accelerate' if f >= 0.5 else 'brake'), possibleActions)
            else:
                return self._pick_available(('right','accelerate' if f >= 0.5 else 'brake'), possibleActions)

     
        if min(l, fl, f, fr, r) < self._very_danger(v):
            steer = 'left' if (fl + l) > (fr + r) else 'right'
            return self._pick_available((steer,'brake'), possibleActions)

        
        if f >= self._clear_front and l >= self._clear_side and r >= self._clear_side:
            steer = 'left' if l > r else ('right' if r > l else 'straight')
            return self._pick_available((steer,'coast'), possibleActions)

        
        if f < self._danger_front(v):
            steer = 'left' if fl > fr else 'right'
            return self._pick_available((steer,'coast'), possibleActions)

        
        steer = 'left' if l > r else ('right' if r > l else 'straight')
        thr   = 'coast' if v > 0.9 else 'accelerate'
        if thr=='accelerate' and f < self._coast_guard:
            thr='coast'
        return self._pick_available((steer, thr), possibleActions)

  
    def chooseAction(self, obs, possibleActions):
        
        if isinstance(obs, (list, tuple)) and len(obs)==4:
            position, angle, velocity, lidar = obs
        else:
            position = obs.get('position',(0.0,0.0))
            angle    = obs.get('angle',0.0)
            velocity = obs.get('velocity',0.0)
            lidar    = obs.get('lidar',[10.0]*5)

        
        a_safe = self._safety_override(velocity, lidar, possibleActions)
        if a_safe is not None:
            self._last_action = a_safe
            return a_safe

       
        s = self.getBin((position, angle, velocity, lidar))

        if random.random() < self._epsilon:
            a = random.choice(list(possibleActions))
        else:
            best_q = -1e18; a = None
            for act in possibleActions:
                q = self._Qvalues.get((s, act), 0.0)
                if q > best_q:
                    best_q, a = q, act
           
            if best_q == 0.0:
                a = self._safety_override(velocity, lidar, possibleActions)

        self._last_action = a
        return a

   
    def updateValues(self, observation1, action, observation2, reward):
        s1 = self.getBin(observation1)
        s2 = self.getBin(observation2)

        next_max = max(self._Qvalues.get((s2, a), 0.0) for a in self._actions_universe())
        old_q = self._Qvalues.get((s1, action), 0.0)
        new_q = (1 - self._learningRate) * old_q + self._learningRate * (reward + self._discountFactor * next_max)
        self._Qvalues[(s1, action)] = new_q

        self._values[s1] = max(self._values.get(s1, 0.0), new_q)

        if self._epsilon > self._epsilon_min:
            self._epsilon = max(self._epsilon_min, self._epsilon * self._epsilon_decay)

    def train(self, repetitions):
       
        for _ in range(int(repetitions)):
            if self._epsilon > self._epsilon_min:
                self._epsilon = max(self._epsilon_min, self._epsilon * self._epsilon_decay)
