import numpy as np
from typing import Dict
from problem import Room, Course, Student, Curriculum, ProblemInstance

def parse_itc2007(filepath: str) -> ProblemInstance:
    """
    Parser for ITC-2007 Track 2 (.tim) Post-Enrolment Course Timetabling instances.
    Format: num_events, num_rooms, num_features, num_students, then 7 data blocks.
    """
    with open(filepath, 'r') as f:
        tokens = f.read().split()
    
    if not tokens:
        raise ValueError(f"Empty file: {filepath}")
    
    # Header
    num_events = int(tokens[0])
    num_rooms = int(tokens[1])
    num_features = int(tokens[2])
    num_students = int(tokens[3])
    num_timeslots = 45  # Standard for ITC-2007 Track 2
    
    ptr = 4
    
    # Room capacities (Size: R)
    room_capacities = [int(x) for x in tokens[ptr : ptr + num_rooms]]
    ptr += num_rooms
    
    # Student-event enrollment (Size: S x E)
    student_events = np.array([int(x) for x in tokens[ptr : ptr + num_students * num_events]]).reshape(num_students, num_events)
    ptr += num_students * num_events
    
    # Event-feature requirements (Size: E x F)
    event_features = np.array([int(x) for x in tokens[ptr : ptr + num_events * num_features]]).reshape(num_events, num_features)
    ptr += num_events * num_features
    
    # Room-feature provided (Size: R x F)
    room_features = np.array([int(x) for x in tokens[ptr : ptr + num_rooms * num_features]]).reshape(num_rooms, num_features)
    ptr += num_rooms * num_features
    
    # Event availability (Size: E x 45)
    event_availability = np.array([int(x) for x in tokens[ptr : ptr + num_events * num_timeslots]]).reshape(num_events, num_timeslots)
    ptr += num_events * num_timeslots
    
    # Event-event relationships (Size: E x E)
    event_relationships = np.array([int(x) for x in tokens[ptr : ptr + num_events * num_events]]).reshape(num_events, num_events)
    
    # Build problem structures
    rooms: Dict[str, Room] = {}
    for r in range(num_rooms):
        rooms[f"R{r}"] = Room(f"R{r}", capacity=room_capacities[r])
    
    courses: Dict[str, Course] = {}
    for e in range(num_events):
        courses[f"E{e}"] = Course(f"E{e}", teacher=f"T{e}", lectures=1, students=np.sum(student_events[:, e]))
    
    students: Dict[str, Student] = {}
    for s in range(num_students):
        enrolled_courses = [f"E{e}" for e in range(num_events) if student_events[s, e] == 1]
        students[f"S{s}"] = Student(f"S{s}", enrolled_courses)
    
    # Create curricula from event relationships (group related events)
    curricula: Dict[str, Curriculum] = {}
    processed = set()
    curriculum_count = 0
    for e in range(num_events):
        if e in processed:
            continue
        # Find all events related to event e
        related = [str(f"E{e}")]
        for other in range(num_events):
            if event_relationships[e, other] == 1 and other != e:
                related.append(f"E{other}")
                processed.add(other)
        processed.add(e)
        curricula[f"CUR{curriculum_count}"] = Curriculum(f"CUR{curriculum_count}", related)
        curriculum_count += 1
    
    # Period constraints: events unavailable in certain timeslots
    period_constraints: Dict[str, list] = {}
    for e in range(num_events):
        unavailable = [t for t in range(num_timeslots) if event_availability[e, t] == 0]
        if unavailable:
            period_constraints[f"E{e}"] = unavailable
    
    # Room constraints: events requiring specific room features
    room_constraints: Dict[str, list] = {}
    for e in range(num_events):
        required_features = [f for f in range(num_features) if event_features[e, f] == 1]
        if required_features:
            # Find rooms that provide these features
            suitable_rooms = []
            for r in range(num_rooms):
                if all(room_features[r, f] == 1 for f in required_features):
                    suitable_rooms.append(f"R{r}")
            if suitable_rooms:
                room_constraints[f"E{e}"] = suitable_rooms
    
    # ITC-2007 Track 2 uses 5 days (9 timeslots per day)
    days = 5
    periods_per_day = 9
    
    instance_name = filepath.split('\\')[-1].replace('.tim', '')
    
    return ProblemInstance(instance_name, rooms, courses, students, curricula,
                          period_constraints, room_constraints, days, periods_per_day)