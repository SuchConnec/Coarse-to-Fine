      SUBROUTINE CORRECT(NUMNOD,NCYCLE,TT,DT2,DT1,X,D,V,MS,A)
C-------------------------------------------------------------------
C     Add user supplied correction forces to global nodal forces.
C
C     Active only when file force_correct_mode.on exists in run dir.
C     File read from the run directory:
C       correction_force.txt
C
C     Expected columns:
C       cycle time node_id fx_corr fy_corr
C
C     The correction is selected by physical time TT. If TT falls
C     between two force rows for a node, the force is linearly
C     interpolated. This routine is called before ACCELE, so A is
C     nodal force here, not acceleration. The table is cached in memory.
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      INTEGER NUMNOD,NCYCLE
      my_real TT,DT2,DT1,TL,TR
      my_real FAVG(2,NUMNOD)
      my_real X(3,*),D(3,*),V(3,*),MS(*),A(3,*)

      INTEGER IOS,IOS2,CYC,NID,N,I,IT,NTCOUNT,I0,I1
      my_real TIN,FX,FY,LAST,TEPS,TOL,DEN,ALPHA,FADD,YADD
      CHARACTER*512 LINE,BUF
      LOGICAL PROBE_MODE,CORRECT_MODE,HASLAST,AUDIT,AVERAGE_MODE

      LOGICAL INIT_DONE
      INTEGER NTARGET
      SAVE INIT_DONE,NTARGET
      DATA INIT_DONE /.FALSE./
      DATA NTARGET /0/

      my_real, ALLOCATABLE, SAVE :: TIMES(:)
      my_real, ALLOCATABLE, SAVE :: FXTAB(:,:),FYTAB(:,:)
      LOGICAL, ALLOCATABLE, SAVE :: HAVE(:,:)

      IF (NUMNOD.GT.0) THEN
        FX = 0.0D0*(X(1,1)+D(1,1)+V(1,1)+MS(1)+DT2)
      ENDIF

      INQUIRE(FILE='force_probe_mode.on',EXIST=PROBE_MODE)
      IF (PROBE_MODE) RETURN

      INQUIRE(FILE='force_correct_mode.on',EXIST=CORRECT_MODE)
      IF (.NOT.CORRECT_MODE) RETURN

      IF (.NOT.INIT_DONE) THEN
        TEPS = 1.0D-15
        NTCOUNT = 0
        HASLAST = .FALSE.
        LAST = 0.0D0
        CYC = NCYCLE

        OPEN(991,FILE='correction_force.txt',STATUS='OLD',
     .       IOSTAT=IOS)
        IF (IOS.NE.0) STOP 'CF: cannot open time table'
 100    CONTINUE
        READ(991,'(A)',IOSTAT=IOS) LINE
        IF (IOS.NE.0) GOTO 110
        BUF = ADJUSTL(LINE)
        IF (LEN_TRIM(BUF).EQ.0) GOTO 100
        IF (BUF(1:1).EQ.'#') GOTO 100
        READ(BUF,*,IOSTAT=IOS2) CYC,TIN,NID,FX,FY
        IF (IOS2.NE.0) STOP 'CF: malformed time-table row'
        IF (HASLAST.AND.TIN.LT.LAST)
     .    STOP 'CF: unordered time table'
        IF (.NOT.HASLAST .OR. TIN.NE.LAST) THEN
          NTCOUNT = NTCOUNT + 1
          LAST = TIN
          HASLAST = .TRUE.
        ENDIF
        GOTO 100
 110    CONTINUE
        CLOSE(991)
        IF (NTCOUNT.LE.0) RETURN

        ALLOCATE(TIMES(NTCOUNT))
        ALLOCATE(FXTAB(NUMNOD,NTCOUNT),FYTAB(NUMNOD,NTCOUNT))
        ALLOCATE(HAVE(NUMNOD,NTCOUNT))
        FXTAB = 0.0D0
        FYTAB = 0.0D0
        HAVE = .FALSE.

        IT = 0
        HASLAST = .FALSE.
        LAST = 0.0D0
        OPEN(991,FILE='correction_force.txt',STATUS='OLD',
     .       IOSTAT=IOS)
        IF (IOS.NE.0) STOP 'CF: cannot open time table'
 120    CONTINUE
        READ(991,'(A)',IOSTAT=IOS) LINE
        IF (IOS.NE.0) GOTO 130
        BUF = ADJUSTL(LINE)
        IF (LEN_TRIM(BUF).EQ.0) GOTO 120
        IF (BUF(1:1).EQ.'#') GOTO 120
        READ(BUF,*,IOSTAT=IOS2) CYC,TIN,NID,FX,FY
        IF (IOS2.NE.0) STOP 'CF: malformed time-table row'
        IF (NID.LT.1 .OR. NID.GT.NUMNOD)
     .    STOP 'CF: invalid internal node id'
        IF (.NOT.HASLAST .OR. TIN.NE.LAST) THEN
          IT = IT + 1
          TIMES(IT) = TIN
          LAST = TIN
          HASLAST = .TRUE.
        ENDIF
        IF (HAVE(NID,IT)) STOP 'CF: duplicate node at time'
        FXTAB(NID,IT) = FX
        FYTAB(NID,IT) = FY
        HAVE(NID,IT) = .TRUE.
        GOTO 120
 130    CONTINUE
        CLOSE(991)
        IF (.NOT.ALL(HAVE)) STOP 'CF: incomplete nodal time frame'
        NTARGET = IT
        INIT_DONE = .TRUE.
      ENDIF

      IF (NTARGET.LE.0) RETURN

      CALL CF_TIME_BRACKET(NTARGET,TIMES,TT,I0,I1,ALPHA)
    
      INQUIRE(FILE='correction_impulse_mode.on',EXIST=AVERAGE_MODE)
      IF (AVERAGE_MODE) THEN
        TL=TT-0.5D0*DT1
        TR=TT+0.5D0*DT2
        CALL CF_FORCE_AVERAGE(NTARGET,NUMNOD,TIMES,FXTAB,FYTAB,
     .                        TL,TR,FAVG)
      ENDIF
      INQUIRE(FILE='force_read_audit.on',EXIST=AUDIT)
      DO N=1,NUMNOD
        IF (HAVE(N,I0) .AND. HAVE(N,I1)) THEN
          FADD = FXTAB(N,I0) + ALPHA*(FXTAB(N,I1)-FXTAB(N,I0))
          YADD = FYTAB(N,I0) + ALPHA*(FYTAB(N,I1)-FYTAB(N,I0))
          IF (AVERAGE_MODE) THEN
            FADD=FAVG(1,N)
            YADD=FAVG(2,N)
            IF (N.EQ.305.OR.N.EQ.28) THEN
              OPEN(984,FILE='correction_impulse_audit.txt',
     .             STATUS='UNKNOWN',POSITION='APPEND',IOSTAT=IOS)
              IF (IOS.NE.0) STOP 'CF: impulse audit open failed'
              WRITE(984,*) NCYCLE,TT,N,TL,TR,FADD,YADD,
     .             FADD*(TR-TL),YADD*(TR-TL)
              CLOSE(984)
            ENDIF
          ENDIF

          IF (AUDIT.AND.(N.EQ.305.OR.N.EQ.28)) THEN
            OPEN(987,FILE='force_read_audit.txt',STATUS='UNKNOWN',
     .           POSITION='APPEND',IOSTAT=IOS)
            IF (IOS.EQ.0) THEN
              WRITE(987,*) NCYCLE,TT,N,I0,I1,TIMES(I0),TIMES(I1),
     .          ALPHA,MS(N),A(1,N),A(2,N),FADD,YADD,
     .          A(1,N)+FADD,A(2,N)+YADD
              CLOSE(987)
            ENDIF
          ENDIF
          A(1,N) = A(1,N) + FADD
          A(2,N) = A(2,N) + YADD
        ENDIF
      ENDDO

      RETURN
      END


      SUBROUTINE CF_TIME_BRACKET(NT,TIMES,TT,I0,I1,W)
#include "implicit_f.inc"
      INTEGER NT,I0,I1,MID
      my_real TIMES(NT),TT,W,TOL
      IF (NT.LE.0) STOP 'CF: empty time table'
      TOL=64*EPSILON(TT)*MAX(ABS(TT),ABS(TIMES(1)),
     .    ABS(TIMES(NT)),TINY(TT))
      IF (TT.LT.TIMES(1)-TOL.OR.TT.GT.TIMES(NT)+TOL) THEN
        WRITE(*,*) 'CF: time outside table:',TT,TIMES(1),TIMES(NT)
        STOP 1
      ENDIF
      IF (TT.LE.TIMES(1)) THEN
        I0=1
        I1=1
        W=0
        RETURN
      ENDIF
      IF (TT.GE.TIMES(NT)) THEN
        I0=NT
        I1=NT
        W=0
        RETURN
      ENDIF
      I0=1
      I1=NT
      DO WHILE (I1-I0.GT.1)
        MID=(I0+I1)/2
        IF (TIMES(MID).LE.TT) THEN
          I0=MID
        ELSE
          I1=MID
        ENDIF
      ENDDO
      IF (TIMES(I1).LE.TIMES(I0)) STOP 'CF: nonpositive interval'
      W=(TT-TIMES(I0))/(TIMES(I1)-TIMES(I0))
      END


      SUBROUTINE CF_FORCE_AVERAGE(NT,NN,TIMES,FX,FY,TL,TR,FAVG)
C     Exact integral of a piecewise-linear force over a velocity cell.
#include "implicit_f.inc"
      INTEGER NT,NN,I,N
      my_real TIMES(NT),FX(NN,NT),FY(NN,NT),TL,TR,FAVG(2,NN)
      my_real A,B,H,WA,WB,W,TOL
      IF (NT.LT.2.OR.TR.LE.TL) STOP 'CF: invalid impulse interval'
      TOL=64*EPSILON(TR)*MAX(ABS(TR),ABS(TIMES(NT)),TINY(TR))
      IF (TR.GT.TIMES(NT)+TOL)
     .  STOP 'CF: force table must cover the forward half step'
      FAVG=0
C     Initial half-cell uses the initial force held to the left of t0.
      IF (TL.LT.TIMES(1)) THEN
        H=MIN(TR,TIMES(1))-TL
        DO N=1,NN
          FAVG(1,N)=H*FX(N,1)
          FAVG(2,N)=H*FY(N,1)
        ENDDO
      ENDIF
      DO I=1,NT-1
        A=MAX(TL,TIMES(I))
        B=MIN(TR,TIMES(I+1))
        IF (B.LE.A) CYCLE
        H=TIMES(I+1)-TIMES(I)
        IF (H.LE.0) STOP 'CF: unordered force integration table'
        WA=(A-TIMES(I))/H
        WB=(B-TIMES(I))/H
        W=0.5D0*(WA+WB)
        DO N=1,NN
          FAVG(1,N)=FAVG(1,N)+(B-A)*
     .      (FX(N,I)+W*(FX(N,I+1)-FX(N,I)))
          FAVG(2,N)=FAVG(2,N)+(B-A)*
     .      (FY(N,I)+W*(FY(N,I+1)-FY(N,I)))
        ENDDO
      ENDDO
      FAVG=FAVG/(TR-TL)
      END
