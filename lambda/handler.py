"""
PitWall Predictor - Lambda Handler v4
All None values handled explicitly throughout.
"""
import json, os, boto3, urllib.request, urllib.parse, logging
from datetime import datetime, timezone
from decimal import Decimal

logger = logging.getLogger()
logger.setLevel(logging.INFO)

TABLE_NAME         = os.environ.get('TABLE_NAME', 'pitwall-predictor-predictions')
SAGEMAKER_ENDPOINT = os.environ.get('SAGEMAKER_ENDPOINT', 'pitwall-predictor-endpoint')
REGION             = os.environ.get('REGION', 'us-east-1')

dynamodb   = boto3.resource('dynamodb', region_name=REGION)
table      = dynamodb.Table(TABLE_NAME)
sm_runtime = boto3.client('sagemaker-runtime', region_name=REGION)

OPENF1 = 'https://api.openf1.org/v1'

SCALER_MEAN = [1.8147798829371133,15.342478293433937,13.887458736719465,23.032178423812034,0.43061550061910686,0.5975721240533719,-0.2822489666842354,-0.4122912230575051,-0.5133187152671826,0.9433119032428083,35.28504535493356,0.7374746318893272,0.15739687647368858,0.5306790296869799,29.034702765680045,1.4637093400649117]
SCALER_SCALE= [0.880093612520817,9.151984576410204,8.926353166689605,12.627339868024231,0.24803501410458667,6.676819208973147,4.064389589107562,3.278119506853584,3.012928585906864,2.7308344119765247,7.362550052518656,0.6788380546112689,0.3641745457195148,0.2774496156701307,18.03159403661665,5.827562447733557]

COMPOUND_MAP   = {'SOFT':3,'MEDIUM':2,'HARD':1,'INTERMEDIATE':4,'WET':5,'UNKNOWN':2}
COMPOUND_CLIFF = {'SOFT':22,'MEDIUM':35,'HARD':50,'INTERMEDIATE':15,'WET':10}

CORS = {'Content-Type':'application/json','Access-Control-Allow-Origin':'*','Access-Control-Allow-Methods':'GET,OPTIONS'}

def ok(body, cache=30):
    h = dict(CORS); h['Cache-Control'] = f'max-age={cache}'
    return {'statusCode':200,'headers':h,'body':json.dumps(body)}

def err(msg, code=400):
    return {'statusCode':code,'headers':CORS,'body':json.dumps({'error':msg})}

def safe_int(v, default=0):
    try: return int(v) if v is not None else default
    except: return default

def safe_float(v, default=0.0):
    try: return float(v) if v is not None else default
    except: return default

def safe_str(v, default=''):
    return str(v) if v is not None else default

def scale(features):
    return [(features[i] - SCALER_MEAN[i]) / SCALER_SCALE[i] for i in range(len(features))]

def openf1_get(endpoint, **params):
    qs  = '&'.join(f'{k}={urllib.parse.quote(str(v))}' for k,v in params.items())
    url = f'{OPENF1}/{endpoint}' + (f'?{qs}' if qs else '')
    try:
        req = urllib.request.Request(url, headers={'User-Agent':'PitWall/4.0'})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode())
            return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning(f'OpenF1 {endpoint}: {e}')
        return []

def compute_features(dn, laps, stints, weather, sc_active, total_laps, baseline):
    try:
        valid = []
        for l in laps:
            dur = l.get('lap_duration')
            num = l.get('lap_number')
            if dur is None or num is None: continue
            try:
                if float(dur) > 60 and float(num) > 0:
                    valid.append(l)
            except: continue
        valid.sort(key=lambda l: float(l['lap_number']))
        if not valid: return None, {}

        current_lap  = safe_int(valid[-1]['lap_number'])
        stints_s     = sorted(stints, key=lambda s: safe_int(s.get('stint_number')))
        cur          = stints_s[-1] if stints_s else {}
        compound_raw = safe_str(cur.get('compound'), 'MEDIUM').upper()
        compound_enc = COMPOUND_MAP.get(compound_raw, 2)
        cliff        = COMPOUND_CLIFF.get(compound_raw, 35)
        tyre_start   = safe_int(cur.get('tyre_age_at_start'))
        lap_start    = safe_int(cur.get('lap_start'), 1)
        tyre_age     = tyre_start + max(0, current_lap - lap_start)
        lap_in_stint = max(0, current_lap - lap_start)
        laps_to_cliff= max(0, cliff - tyre_age)
        cliff_pct    = min(1.0, tyre_age / cliff) if cliff > 0 else 0

        stint_laps = [l for l in valid if float(l['lap_number']) >= lap_start]
        recent     = valid[-3:]
        recent_avg = sum(float(l['lap_duration']) for l in recent) / len(recent)
        lap_delta  = recent_avg - (baseline or recent_avg)

        def slope(ll, n):
            sl = ll[-n:]
            if len(sl) < 2: return 0.0
            t  = [float(l['lap_duration']) for l in sl]
            xs = list(range(len(t)))
            xm = sum(xs)/len(xs); ym = sum(t)/len(t)
            num2 = sum((x-xm)*(y-ym) for x,y in zip(xs,t))
            den  = sum((x-xm)**2 for x in xs) or 1
            return num2/den

        deg3 = slope(stint_laps, 3)
        deg5 = slope(stint_laps, 5)
        deg8 = slope(stint_laps, 8)

        s3_delta = 0.0
        s3 = valid[-1].get('duration_sector_3')
        if s3 is not None:
            try:
                s3f = float(s3)
                all_s3 = sorted([float(l['duration_sector_3']) for l in valid
                                 if l.get('duration_sector_3') is not None
                                 and float(l['duration_sector_3']) > 0])
                if all_s3:
                    s3_delta = s3f - all_s3[max(0, int(len(all_s3)*0.10)-1)]
            except: pass

        track_temp     = 35.0
        if weather:
            try: track_temp = float(weather[-1].get('track_temperature') or 35)
            except: pass

        thermal_stress = (track_temp / 40.0) * cliff_pct * compound_enc
        sc_flag        = 1 if sc_active else 0
        race_pct       = current_lap / total_laps if total_laps > 0 else 0
        laps_remaining = max(0, total_laps - current_lap)

        recent5     = valid[-5:]
        recent_best = min(float(l['lap_duration']) for l in recent5)
        recent_fl   = recent_avg - recent_best

        features = [compound_enc, tyre_age, lap_in_stint, laps_to_cliff,
                    cliff_pct, lap_delta, deg3, deg5, deg8,
                    s3_delta, track_temp, thermal_stress, sc_flag,
                    race_pct, laps_remaining, recent_fl]

        meta = {
            'current_lap':           current_lap,
            'compound':              compound_raw,
            'tyre_age':              tyre_age,
            'laps_to_cliff':         laps_to_cliff,
            'cliff_pct':             round(cliff_pct*100, 1),
            'lap_delta_from_median': round(lap_delta, 3),
            'deg_rate':              round(deg5, 4),
            'track_temp':            round(track_temp, 1),
            'thermal_stress':        round(thermal_stress, 3),
            's3_delta':              round(s3_delta, 3),
            'sc_active':             bool(sc_active),
            'race_pct':              round(race_pct*100, 1),
            'laps_remaining':        laps_remaining,
        }
        return features, meta
    except Exception as e:
        logger.error(f'Feature error driver {dn}: {e}')
        return None, {}

def call_sagemaker(scaled_list):
    try:
        csv = '\n'.join(','.join(str(round(f,6)) for f in row) for row in scaled_list)
        resp = sm_runtime.invoke_endpoint(
            EndpointName=SAGEMAKER_ENDPOINT,
            ContentType='text/csv',
            Body=csv
        )
        result = resp['Body'].read().decode('utf-8').strip()
        probs = []
        for line in result.split('\n'):
            line = line.strip()
            if not line: continue
            try:
                parts = line.split(',')
                probs.append(float(parts[1]) if len(parts)==2 else float(parts[0]))
            except: probs.append(0.5)
        return probs
    except Exception as e:
        logger.error(f'SageMaker error: {e}')
        return []

def run_predictions(session_key):
    logger.info(f'Session {session_key}')
    all_laps    = openf1_get('laps',         session_key=session_key)
    all_stints  = openf1_get('stints',       session_key=session_key)
    all_weather = openf1_get('weather',      session_key=session_key)
    drivers     = openf1_get('drivers',      session_key=session_key)
    rc_msgs     = openf1_get('race_control', session_key=session_key)
    positions   = openf1_get('position',     session_key=session_key)

    if not drivers or not all_laps:
        return []

    sc_active = any(
        'SAFETY CAR' in safe_str(m.get('message')).upper() or
        'VIRTUAL SAFETY' in safe_str(m.get('message')).upper()
        for m in rc_msgs[-20:]
    )

    total_laps = 60
    for l in all_laps:
        try:
            n = l.get('lap_number')
            if n is not None:
                total_laps = max(total_laps, int(float(n)))
        except: pass

    laps_by={} ; stints_by={} ; pos_by={}
    for l in all_laps:
        laps_by.setdefault(safe_str(l.get('driver_number')), []).append(l)
    for s in all_stints:
        stints_by.setdefault(safe_str(s.get('driver_number')), []).append(s)
    for p in positions:
        pos_by.setdefault(safe_str(p.get('driver_number')), []).append(p)

    # Find leader safely
    def sort_pos(p):
        try: return (int(float(p.get('position') or 99)), safe_str(p.get('date')))
        except: return (99, '')
    pos_sorted = sorted(positions, key=sort_pos)
    leader_dn  = safe_str(pos_sorted[0].get('driver_number')) if pos_sorted else ''

    leader_pace = None
    leader_laps = [l for l in laps_by.get(leader_dn, [])
                   if safe_float(l.get('lap_duration')) > 60]
    if leader_laps:
        def sort_lap(l):
            try: return int(float(l.get('lap_number') or 0))
            except: return 0
        ll     = sorted(leader_laps, key=sort_lap)[-5:]
        leader_pace = sum(float(l['lap_duration']) for l in ll) / len(ll)

    driver_data = []
    for d in drivers:
        dn    = safe_str(d.get('driver_number'))
        laps  = sorted(laps_by.get(dn, []),
                       key=lambda l: safe_float(l.get('lap_number')))
        clean = [l for l in laps if safe_float(l.get('lap_duration')) > 60]
        if len(clean) < 3: continue
        times    = sorted(safe_float(l['lap_duration']) for l in clean)
        baseline = times[len(times)//4]

        feats, meta = compute_features(dn, laps, stints_by.get(dn,[]),
                                       all_weather, sc_active, total_laps, baseline)
        if feats is None: continue

        drv_pos = 99
        drv_poss = sorted(pos_by.get(dn, []),
                          key=lambda p: safe_str(p.get('date')), reverse=True)
        if drv_poss:
            try: drv_pos = int(float(drv_poss[0].get('position') or 99))
            except: drv_pos = 99

        drv_gap = None
        if leader_pace and drv_pos > 1:
            rt = [safe_float(l.get('lap_duration')) for l in laps[-3:]
                  if safe_float(l.get('lap_duration')) > 60]
            if rt:
                drv_gap = round((sum(rt)/len(rt) - leader_pace) * max(1, drv_pos-1), 2)

        driver_data.append({'dn':dn,'driver':d,'features':feats,'meta':meta,
                            'position':drv_pos,'gap':drv_gap})

    if not driver_data: return []

    scaled = [scale(dd['features']) for dd in driver_data]
    probs  = call_sagemaker(scaled)

    timestamp = datetime.now(timezone.utc).isoformat()
    results   = []

    for i, dd in enumerate(driver_data):
        dn   = dd['dn']; d = dd['driver']; meta = dd['meta']
        prob = probs[i] if i < len(probs) else 0.5
        pred = 1 if prob >= 0.35 else 0

        if pred==1:
            if prob>=0.75:   urgency='CRITICAL'; label='PIT NEXT LAP'
            elif prob>=0.55: urgency='WARN';     label='Pit in ~2 laps'
            else:            urgency='WATCH';    label='Pit in ~5 laps'
        else:
            urgency='SAFE'; label='No pit soon'

        prediction = {
            'driver_number':    dn,
            'driver_code':      safe_str(d.get('name_acronym'), '???'),
            'driver_name':      safe_str(d.get('full_name'), 'Unknown'),
            'team':             safe_str(d.get('team_name')),
            'team_colour':      safe_str(d.get('team_colour'), 'FFFFFF'),
            'position':         dd['position'],
            'gap_to_leader':    dd['gap'],
            'prediction':       pred,
            'prediction_label': label,
            'urgency':          urgency,
            'confidence':       round(prob*100, 1),
            'probabilities': {
                'no_pit':        round((1-prob)*100, 1),
                'pit_in_5_laps': round(prob*30, 1) if urgency=='WATCH' else 0,
                'pit_in_2_laps': round(prob*100, 1) if urgency=='WARN' else 0,
                'pit_next_lap':  round(prob*100, 1) if urgency=='CRITICAL' else 0,
            },
            'sc_active': sc_active,
            **meta,
        }
        results.append(prediction)

        item = {'pk':f'SESSION#{session_key}','sk':f'DRIVER#{dn.zfill(3)}',
                'updated_at':timestamp,
                'ttl':int(datetime.now(timezone.utc).timestamp())+86400}
        for k,v in prediction.items():
            if v is None: continue
            if isinstance(v, float): item[k]=Decimal(str(round(v,4)))
            elif isinstance(v, dict):
                item[k]={dk:(Decimal(str(round(dv,4))) if isinstance(dv,float) else dv)
                         for dk,dv in v.items() if dv is not None}
            else: item[k]=v
        try: table.put_item(Item=item)
        except Exception as e: logger.error(f'DynamoDB {dn}: {e}')

    try:
        table.put_item(Item={'pk':f'SESSION#{session_key}','sk':'META',
            'driver_count':len(results),'sc_active':sc_active,
            'total_laps':total_laps,'updated_at':timestamp,
            'ttl':int(datetime.now(timezone.utc).timestamp())+86400})
    except: pass

    logger.info(f'Done: {len(results)} drivers')
    return results

def serve_predictions(session_key):
    resp    = table.query(KeyConditionExpression=boto3.dynamodb.conditions.Key('pk').eq(f'SESSION#{session_key}'))
    items   = resp.get('Items', [])
    meta    = next((i for i in items if i.get('sk')=='META'), {})
    drivers = [i for i in items if safe_str(i.get('sk')).startswith('DRIVER#')]
    def dec(o):
        if isinstance(o,Decimal): return float(o)
        if isinstance(o,dict): return {k:dec(v) for k,v in o.items()}
        if isinstance(o,list): return [dec(v) for v in o]
        return o
    drivers = sorted([dec(d) for d in drivers], key=lambda d: d.get('position',99))
    return ok({'session_key':session_key,'meta':dec(meta),'drivers':drivers})

def handler(event, context):
    if event.get('source')=='aws.events' or 'detail-type' in event:
        sessions = openf1_get('sessions', session_type='Race')
        if sessions:
            sessions.sort(key=lambda s: safe_str(s.get('date_start')), reverse=True)
            key = sessions[0].get('session_key')
            if key:
                r = run_predictions(key)
                return {'statusCode':200,'body':json.dumps({'drivers_predicted':len(r)})}
        return {'statusCode':200,'body':'No active session'}

    path   = event.get('path', '/')
    method = event.get('httpMethod', 'GET')
    if method=='OPTIONS': return ok({})

    parts = [p for p in path.split('/') if p]

    if len(parts)==1 and parts[0]=='sessions':
        s = openf1_get('sessions', session_type='Race', year=2026)
        s.extend(openf1_get('sessions', session_type='Race', year=2025))
        s.sort(key=lambda x: safe_str(x.get('date_start')), reverse=True)
        return ok(s[:30], cache=300)

    if len(parts)==2 and parts[0]=='predictions':
        try: return serve_predictions(int(parts[1]))
        except Exception as e: return err(str(e), 500)

    if len(parts)==2 and parts[0]=='trigger':
        try:
            r = run_predictions(int(parts[1]))
            return ok({'drivers_predicted':len(r),'session_key':int(parts[1])})
        except Exception as e:
            logger.error(str(e), exc_info=True)
            return err(str(e), 500)

    return err(f'Unknown path: {path}', 404)
