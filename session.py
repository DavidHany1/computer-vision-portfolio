from dataclasses import dataclass

@dataclass
class Session:
    elapsed: float = 0
    start: float | None = None
    last: float | None = None
    since: float | None = None
    present: bool = False
    warning: bool = False

    def time(self,t):
        return self.elapsed + (max(0,t-self.start) if self.start is not None else 0)

    def toggle(self,t):
        if self.start is None:
            self.start=t
        else:
            self.elapsed=self.time(t)
            self.start=None
            self.clear()

    def clear(self):
        self.last=self.since=None
        self.warning=False

    def update(self,t,phone=None):
        if self.start is None or (self.last is not None and t-self.last>1):
            self.clear()
        if self.start is None or phone is None or t==self.last:
            return
        if self.since is None or self.present!=phone:
            self.since=t
        self.last=t
        self.present=phone
        if t-self.since >= (2 if phone else 1):
            self.warning=phone

class Gate:
    def __init__(self):
        self.pose=''
        self.since=0
        self.fired=-10
        self.armed=True

    def step(self,t,pose):
        if pose!=self.pose:
            self.since=t
            self.pose=pose
        if pose=='NONE':
            if t-self.since>=.4:
                self.armed=True
        elif self.armed and t-self.since>=.5 and t-self.fired>=1:
            self.fired=t
            self.armed=False
            return pose
